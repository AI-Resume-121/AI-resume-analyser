"""Renders each blueprint with two models to build the paired test documents.

    # Cost estimate and prompts only - makes no API call:
    python -m data.gen.generate_paired --dry-run --blueprints 15

    # Small real run against both models:
    python -m data.gen.generate_paired --blueprints 5 --models deepseek/x,other/y --max-spend-usd 0.10

Each blueprint is written as prose by every model given. Both renderings carry
the SAME gold skill set - only the wording differs - so the per-blueprint F1
difference isolates author style from task difficulty.

A rendering is accepted only if every blueprint skill is locatable in the text.
A model that silently omits a skill would otherwise make the two halves of a
pair unequal and destroy the pairing, so the rendering is rejected instead and
its partner is dropped with it: an unpaired document cannot enter a paired
analysis.

Spending is capped. The cap is enforced from token usage reported by the API
after every call, and the run stops the moment the projected total would exceed
it - so a pricing mistake costs one call, not the whole budget.
"""

from __future__ import annotations

import sys as _sys

# Generated documents contain characters cp1252 cannot encode (non-breaking
# hyphens, dashes, quotes). Without this, printing a rejection reason kills
# the script on Windows *after* the data is written - the work survives but
# the summary is lost and the exit looks like a crash.
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Final

from app.core.config import PROJECT_ROOT, GatewaySettings
from app.llm.schema import (
    EducationEntry,
    EvidenceSpan,
    ExtractedSkill,
    JobExtraction,
    Requirement,
    ResumeExtraction,
)
from app.parsing.normalizer import normalize_text
from app.parsing.section_segmenter import section_for_offset, segment_sections
from app.skills.normalizer import canonical_form, load_alias_map
from app.skills.taxonomy import load_taxonomy
from data.gen.blueprints import Blueprint, build_blueprints, render_prompt
from data.gen.gateway_client import GatewayClient
from data.gen.generate_templated import JOB_INSTRUCTION, RESUME_INSTRUCTION
from data.gen.fact_checks import fact_fix_instruction, fact_violations
from data.gen.placeholders import PROMPT_RULES, describe_violations, violations
from data.gen.instruct_schema import (
    ExampleTags,
    GenerationMethod,
    GeneratorInfo,
    InstructExample,
    LabelSource,
    Provenance,
    TaskKind,
    dump_output,
    write_jsonl,
)
from data.gen.skill_pool import build_skill_pool
from data.gen.spans import SpanNotFound, locate_span
from data.gen.spend_ledger import (
    DEFAULT_CAP_INR,
    DEFAULT_PER_CALL_OVERHEAD_INR,
    CALIBRATED_COMPLETION_INR_PER_MTOK,
    CALIBRATED_PROMPT_INR_PER_MTOK,
    DEFAULT_USD_TO_INR,
    BudgetExceeded,
    ModelPrice,
    RunGuard,
    SpendLedger,
)

DEFAULT_OUT: Final[Path] = PROJECT_ROOT / "data" / "instruct" / "raw" / "paired_test.jsonl"

#: Per-attempt rejection log. Committed: it holds blueprint IDs and skill names
#: only, and is the evidence for the rejection-sampling bias in DATASET.md.
REJECTIONS_OUT: Final[Path] = (
    PROJECT_ROOT / "data" / "instruct" / "raw" / "paired_test_rejections.json"
)

#: Assumed tokens per rendering when estimating before any call. Output is
#: capped by MAX_OUTPUT_TOKENS, which is what the ledger charges worst-case.
ESTIMATED_PROMPT_TOKENS: Final[int] = 320
ESTIMATED_OUTPUT_TOKENS: Final[int] = 700
MAX_OUTPUT_TOKENS: Final[int] = 1600

#: Attempts per rendering. Attempts after the first name the specific defect
#: (omitted skills, or unsafe contact details) rather than repeating the
#: original instruction. Only a *failed* rendering is retried, so a model
#: that succeeds first time costs one call.
RENDER_ATTEMPTS: Final[int] = 3


class RenderRejected(ValueError):
    """Raised when a rendering does not faithfully express its blueprint.

    Collects every defect at once - unsafe contact details, omitted skills,
    contradicted dates - so a single retry can name all of them. Fixing one
    defect per attempt would exhaust the attempts on documents with several.
    """

    def __init__(
        self,
        message: str,
        *,
        kinds: tuple[str, ...],
        missing: tuple[str, ...] = (),
        fix_instruction: str = "",
    ) -> None:
        """Initialize RenderRejected with its inputs and dependencies."""
        super().__init__(message)
        self.kinds = kinds
        self.missing = missing
        #: What to tell the model on the retry. Naming the specific defect works
        #: far better than repeating the original instruction.
        self.fix_instruction = fix_instruction


def label_rendering(blueprint: Blueprint, document: str) -> ResumeExtraction | JobExtraction:
    """Attach the blueprint's gold facts to one rendered document.

    Raises:
        RenderRejected: If the document has unsafe contact details, omits a
            blueprint skill, or states employment facts that contradict the
            blueprint - all collected into one rejection.
    """
    kinds: list[str] = []
    messages: list[str] = []
    instructions: list[str] = []

    # Contact details: a document that could reach a real person is never
    # accepted, however good its skill coverage.
    found = violations(document)
    if found:
        kinds.append("placeholder")
        messages.append(f"unsafe contact details ({describe_violations(found)})")
        instructions.append(
            "That draft used contact details that are not safe placeholders "
            f"({describe_violations(found)}). " + PROMPT_RULES
        )

    # Dates and stated experience: otherwise the gold experience_years is not
    # supported by the text even when every skill is present.
    problems = fact_violations(blueprint, document)
    if problems:
        kinds.append("facts")
        messages.append(f"contradicted facts ({'; '.join(problems)})")
        instructions.append(fact_fix_instruction(blueprint, document, problems))

    sections = segment_sections(document)
    skills: list[ExtractedSkill] = []
    missing: list[str] = []

    for surface, canonical_id in blueprint.skills:
        try:
            start, end = locate_span(document, surface)
        except SpanNotFound:
            missing.append(surface)
            continue
        skills.append(
            ExtractedSkill(
                name=surface,
                canonical_id=canonical_id,
                evidence_span=EvidenceSpan(start=start, end=end, text=document[start:end]),
                section=section_for_offset(sections, start),
                requirement=(
                    Requirement(blueprint.requirement_for(surface))
                    if blueprint.is_job
                    else None
                ),
            )
        )

    if missing:
        kinds.insert(0, "omission")
        messages.insert(0, f"omitted {len(missing)} skill(s): {missing}")
        instructions.insert(
            0,
            "That draft left out these required skills: " + ", ".join(missing)
            + ". Each must appear, spelled as listed.",
        )

    if kinds:
        raise RenderRejected(
            "rendering " + "; ".join(messages),
            kinds=tuple(kinds),
            missing=tuple(missing),
            fix_instruction=(
                " ".join(instructions)
                + " Rewrite the whole document fixing all of this, and keep every "
                "required skill."
            ),
        )

    education = EducationEntry(
        degree=blueprint.degree,
        field=blueprint.field,
        institution=blueprint.institution if not blueprint.is_job else None,
        year=blueprint.graduation_year if not blueprint.is_job else None,
    )
    if blueprint.is_job:
        return JobExtraction(
            skills=skills,
            experience_years_required=blueprint.experience_years,
            education_required=[education],
        )
    return ResumeExtraction(
        skills=skills,
        experience_years=blueprint.experience_years,
        education=[education],
    )


def build_example(
    blueprint: Blueprint,
    document: str,
    extraction: ResumeExtraction | JobExtraction,
    *,
    served_model: str,
    requested_model: str,
    generated_date: str,
    temperature: float,
    train_surfaces: frozenset[str],
) -> InstructExample:
    """Wrap one accepted rendering as a dataset example."""
    model_slug = requested_model.replace("/", "-").replace(".", "")
    return InstructExample(
        id=f"{blueprint.blueprint_id}-{model_slug}",
        task=TaskKind.JOB if blueprint.is_job else TaskKind.RESUME,
        instruction=JOB_INSTRUCTION if blueprint.is_job else RESUME_INSTRUCTION,
        input=document,
        output=dump_output(extraction),
        provenance=Provenance(
            synthetic=True,
            method=GenerationMethod.FREEFORM_GATEWAY,
            # Facts come from the blueprint, so they are exact; only the
            # placement of each span depends on what the model wrote. A human
            # still verifies every test example.
            label_source=LabelSource.BY_CONSTRUCTION,
            human_verified=False,
            generator=GeneratorInfo(
                gateway="aicredits",
                model=served_model,
                requested_model=requested_model,
                generated_date=generated_date,
                temperature=temperature,
            ),
            template_id=blueprint.blueprint_id,
            note=f"paired blueprint rendering; renderer={requested_model}",
        ),
        tags=ExampleTags(
            subset="freeform",
            seniority=blueprint.seniority,
            difficulty="hard",
            unseen_skill_count=sum(
                1 for s, _ in blueprint.skills if canonical_form(s) not in train_surfaces
            ),
            blueprint_id=blueprint.blueprint_id,
        ),
    )


def build_price(args: argparse.Namespace) -> ModelPrice:
    """Resolve the price to charge, preferring gateway-reported figures.

    Falls back to the pessimistic default rather than to zero: an unknown price
    must not be treated as free, or the cap stops capping.
    """
    if args.prompt_inr_per_mtok is not None and args.completion_inr_per_mtok is not None:
        return ModelPrice.from_inr_per_mtok(
            args.prompt_inr_per_mtok, args.completion_inr_per_mtok
        )
    if args.prompt_usd_per_mtok is not None and args.completion_usd_per_mtok is not None:
        return ModelPrice.from_usd_per_mtok(
            args.prompt_usd_per_mtok, args.completion_usd_per_mtok,
            usd_to_inr=args.usd_to_inr,
        )
    # Calibrated against the dashboard, not the pessimistic placeholder: the
    # placeholder is ~7x the measured rate, so the stop rule would halt a run
    # at a seventh of real capacity. Calibrated prices still overestimate.
    return ModelPrice.from_inr_per_mtok(
        CALIBRATED_PROMPT_INR_PER_MTOK, CALIBRATED_COMPLETION_INR_PER_MTOK
    )


def estimate_inr(renderings: int, price: ModelPrice, overhead: Decimal) -> str:
    """Pre-run cost estimate from assumed token counts, in INR."""
    per_call = price.cost_inr(
        ESTIMATED_PROMPT_TOKENS, ESTIMATED_OUTPUT_TOKENS, overhead_inr=overhead
    )
    worst = price.cost_inr(
        ESTIMATED_PROMPT_TOKENS, MAX_OUTPUT_TOKENS, overhead_inr=overhead
    )
    return (
        f"{renderings} rendering(s): expected INR {per_call * renderings:.4f}, "
        f"worst case INR {worst * renderings:.4f} "
        f"(expected {ESTIMATED_OUTPUT_TOKENS} output tokens, cap {MAX_OUTPUT_TOKENS})"
    )


def generate(
    blueprint_count: int,
    models: list[str],
    *,
    seed: int,
    temperature: float,
    ledger: SpendLedger,
    price: ModelPrice,
    targets: dict[str, int] | None = None,
    guard: RunGuard | None = None,
) -> tuple[list[InstructExample], list[str], list[dict[str, object]], int]:
    """Render blueprints with every model, keeping only complete pairs.

    With ``targets`` set (task -> complete pairs wanted), blueprints of a task
    whose target is met are skipped and the run stops once every target is met,
    so over-generation costs only what the observed yield requires. Blueprints
    are prefix-stable for a fixed seed, so stopping early never changes the
    blueprints that were rendered.

    The ledger is consulted before every call and written after every call, so
    an interruption leaves an accurate cumulative total rather than an
    understated one.

    Returns:
        ``(examples, notes, rejections, blueprints_rendered)``. ``rejections``
        holds one record per failed *attempt*, including attempts later fixed
        by a retry, so the rejection-sampling bias can be quantified.
    """
    pool = build_skill_pool(load_taxonomy(), load_alias_map())
    train_surfaces = pool.train_surface_forms
    blueprints = build_blueprints(blueprint_count, pool, seed=seed)

    accepted: dict[str, list[InstructExample]] = {}
    notes: list[str] = []
    rejections: list[dict[str, object]] = []
    rendered = 0

    guard = guard or RunGuard()

    def pairs_for(task: str) -> int:
        """Count accepted pairs for the requested task."""
        return sum(1 for pair in accepted.values() if pair[0].task.value == task)

    try:
        for blueprint in blueprints:
            if targets is not None:
                if all(pairs_for(task) >= n for task, n in targets.items()):
                    break
                if pairs_for(blueprint.task) >= targets.get(blueprint.task, 0):
                    continue
            rendered += 1
            _render_blueprint(
                blueprint, models, temperature=temperature, ledger=ledger,
                price=price, train_surfaces=train_surfaces, accepted=accepted,
                notes=notes, rejections=rejections, guard=guard,
            )
    except BudgetExceeded as exc:
        # The cap did its job. Completed pairs are kept - they were paid for -
        # and the blueprint in progress is discarded, since half a pair cannot
        # enter a paired analysis.
        notes.append(f"BUDGET STOP: {exc}")

    examples = [e for pair in accepted.values() for e in pair]
    return examples, notes, rejections, rendered


def _render_blueprint(
    blueprint: Blueprint,
    models: list[str],
    *,
    temperature: float,
    ledger: SpendLedger,
    price: ModelPrice,
    train_surfaces: frozenset[str],
    accepted: dict[str, list[InstructExample]],
    notes: list[str],
    rejections: list[dict[str, object]],
    guard: RunGuard,
) -> None:
    """Render one blueprint with every model; record a pair only if complete."""
    messages = render_prompt(blueprint)
    per_blueprint: list[InstructExample] = []

    for model in models:
        client = GatewayClient(
            GatewaySettings(model=model), purpose="test_rendering"
        )
        attempt_messages = messages
        document = ""
        extraction = None
        failure = ""

        # Up to RENDER_ATTEMPTS; retries name the specific defect, which works
        # far better than repeating the original instruction verbatim.
        for attempt in range(1, RENDER_ATTEMPTS + 1):
            # Raises BudgetExceeded, caught in generate(): completed pairs are
            # kept and this blueprint, now half-rendered, is discarded.
            ledger.assert_room_for(
                price,
                max_prompt_tokens=ESTIMATED_PROMPT_TOKENS,
                max_output_tokens=MAX_OUTPUT_TOKENS,
            )
            guard.before_call()
            try:
                result = client.chat(
                    attempt_messages,
                    temperature=temperature,
                    max_tokens=MAX_OUTPUT_TOKENS,
                )
            except Exception as exc:
                failure = f"call failed: {exc}"
                guard.failure(exc)  # raises RunawayStop on repeated failures
                break
            guard.success()
            # Cached replies cost nothing, so they are not charged.
            if not result.cached:
                ledger.record(
                    script="generate_paired",
                    model=result.served_model,
                    price=price,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                )

            document = normalize_text(result.text)
            try:
                extraction = label_rendering(blueprint, document)
                break
            except RenderRejected as exc:
                failure = str(exc)
                rejections.append(
                    {
                        "blueprint_id": blueprint.blueprint_id,
                        "task": blueprint.task,
                        "model": model,
                        "attempt": attempt,
                        "kind": "+".join(exc.kinds),
                        "missing": list(exc.missing),
                        "final": attempt == RENDER_ATTEMPTS or not exc.fix_instruction,
                    }
                )
                if attempt == RENDER_ATTEMPTS or not exc.fix_instruction:
                    break
                attempt_messages = messages + [
                    {"role": "assistant", "content": result.text},
                    {
                        "role": "user",
                        "content": exc.fix_instruction
                        + " Reply with the document text only.",
                    },
                ]
            except ValueError as exc:
                failure = str(exc)
                break

        if extraction is None:
            notes.append(f"{blueprint.blueprint_id} [{model}]: {failure}")
            break

        per_blueprint.append(
            build_example(
                blueprint,
                document,
                extraction,
                served_model=result.served_model,
                requested_model=model,
                generated_date=result.generated_date,
                temperature=temperature,
                train_surfaces=train_surfaces,
            )
        )

    if len(per_blueprint) == len(models):
        accepted[blueprint.blueprint_id] = per_blueprint
    elif per_blueprint:
        notes.append(
            f"{blueprint.blueprint_id}: dropped {len(per_blueprint)} complete "
            "rendering(s) - an unpaired document cannot enter a paired analysis"
        )



def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blueprints", type=int, default=15,
                        help="Blueprints to build. With --target-pairs, the maximum.")
    parser.add_argument("--target-resume-pairs", type=int, default=None,
                        help="Complete resume pairs wanted.")
    parser.add_argument("--target-job-pairs", type=int, default=None,
                        help="Complete job-description pairs wanted.")
    parser.add_argument("--max-calls", type=int, default=500,
                        help="Stop the run after this many calls (runaway guard).")
    parser.add_argument("--rejections-out", type=Path, default=REJECTIONS_OUT)
    parser.add_argument("--models", default="", help="Comma-separated gateway model IDs.")
    parser.add_argument("--seed", type=int, default=20260110)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--cap-inr", type=Decimal, default=DEFAULT_CAP_INR,
                        help="Cumulative cap across ALL runs, not per run.")
    parser.add_argument("--overhead-inr", type=Decimal, default=DEFAULT_PER_CALL_OVERHEAD_INR)
    parser.add_argument("--prompt-inr-per-mtok", type=Decimal, default=None)
    parser.add_argument("--completion-inr-per-mtok", type=Decimal, default=None)
    parser.add_argument("--prompt-usd-per-mtok", type=Decimal, default=None)
    parser.add_argument("--completion-usd-per-mtok", type=Decimal, default=None)
    parser.add_argument("--usd-to-inr", type=Decimal, default=DEFAULT_USD_TO_INR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true",
                        help="Show prompts and the estimate; makes no API call.")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    price = build_price(args)
    ledger = SpendLedger(cap_inr=args.cap_inr, per_call_overhead_inr=args.overhead_inr)

    if args.dry_run:
        pool = build_skill_pool(load_taxonomy(), load_alias_map())
        blueprints = build_blueprints(args.blueprints, pool, seed=args.seed)
        renderings = args.blueprints * max(len(models), 2)
        print(f"blueprints   : {len(blueprints)} "
              f"({sum(1 for b in blueprints if not b.is_job)} resumes, "
              f"{sum(1 for b in blueprints if b.is_job)} jobs)")
        print(f"models       : {models or '(none given; assuming 2)'}")
        print(f"renderings   : {renderings}")
        print(f"price        : {price.describe()}")
        print(f"estimate     : {estimate_inr(renderings, price, args.overhead_inr)}")
        print(f"{ledger.summary()}")
        print()
        print("=" * 72)
        print(render_prompt(blueprints[0])[1]["content"])
        print("=" * 72)
        print(render_prompt(blueprints[1])[1]["content"])
        return 0

    if len(models) < 2:
        print("--models needs at least two comma-separated IDs "
              "(discover them with: python scripts/list_models.py)", file=sys.stderr)
        return 2

    print(f"price    : {price.describe()}")
    print(f"estimate : {estimate_inr(args.blueprints * len(models), price, args.overhead_inr)}")
    print(f"{ledger.summary()}")
    print()

    targets: dict[str, int] | None = None
    if args.target_resume_pairs is not None or args.target_job_pairs is not None:
        targets = {
            "resume_extraction": args.target_resume_pairs or 0,
            "job_extraction": args.target_job_pairs or 0,
        }
    calls_before = len(ledger.entries)
    spent_before = ledger.total_inr
    examples, notes, rejections, rendered = generate(
        args.blueprints, models, seed=args.seed, temperature=args.temperature,
        ledger=ledger, price=price, targets=targets,
        guard=RunGuard(max_calls=args.max_calls),
    )

    for example in examples:
        if not example.spans_are_consistent():
            print(f"{example.id}: inconsistent spans", file=sys.stderr)
            return 1

    written = write_jsonl(examples, args.out) if examples else 0
    args.rejections_out.parent.mkdir(parents=True, exist_ok=True)
    args.rejections_out.write_text(
        json.dumps({"models": models, "blueprints_rendered": rendered,
                    "rejections": rejections}, indent=2) + "\n",
        encoding="utf-8",
    )
    pairs = len({e.tags.blueprint_id for e in examples})

    print(f"wrote {written} document(s) in {pairs} complete pair(s) -> {args.out}")
    print(f"yield      : {pairs} complete pair(s) / {rendered} blueprint(s) rendered"
          f" = {pairs / max(rendered, 1):.0%}")
    for task in ("resume_extraction", "job_extraction"):
        task_pairs = len({e.tags.blueprint_id for e in examples if e.task.value == task})
        print(f"  {task:18}: {task_pairs} complete pair(s)")
    print(f"calls made : {len(ledger.entries) - calls_before} "
          f"(INR {ledger.total_inr - spent_before} this run)")
    print(f"{ledger.summary()}")
    by_model: dict[str, int] = {}
    for example in examples:
        key = example.provenance.generator.requested_model
        by_model[key] = by_model.get(key, 0) + 1
    print(f"by model   : {by_model}")

    print()
    print("rejected attempts by model (including attempts later fixed by a retry):")
    for model in models:
        mine = [r for r in rejections if r["model"] == model]
        final = [r for r in mine if r["final"]]
        print(f"  {model}: {len(mine)} rejected attempt(s), {len(final)} final failure(s)")
        omitted = Counter(s for r in mine for s in r["missing"])
        for skill, count in omitted.most_common(10):
            print(f"      {count}x  {skill}")
        kinds = Counter(k for r in mine for k in str(r["kind"]).split("+"))
        for kind in ("facts", "placeholder"):
            if kinds.get(kind):
                print(f"      {kinds[kind]}x  {kind} violation")
    print(f"rejection log: {args.rejections_out}")

    budget_notes = [n for n in notes if n.startswith("BUDGET STOP")]
    if budget_notes:
        print()
        print(budget_notes[0])
    if targets is not None:
        short = {
            task: n for task, n in targets.items()
            if len({e.tags.blueprint_id for e in examples if e.task.value == task}) < n
        }
        if short:
            print()
            print(f"TARGET NOT REACHED for {sorted(short)} after {rendered} blueprint(s).")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
