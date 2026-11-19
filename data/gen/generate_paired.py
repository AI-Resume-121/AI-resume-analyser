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

import argparse
import sys
from dataclasses import dataclass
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

DEFAULT_OUT: Final[Path] = PROJECT_ROOT / "data" / "instruct" / "raw" / "paired_test.jsonl"

#: Fallback price per million tokens when the gateway reports none, USD.
#: Deliberately pessimistic: a cap computed from a too-low price would not cap.
#: Verify against your dashboard; --price-per-mtok overrides it.
FALLBACK_PRICE_PER_MTOK: Final[float] = 2.00

#: Assumed tokens per rendering when estimating before any call.
ESTIMATED_PROMPT_TOKENS: Final[int] = 320
ESTIMATED_OUTPUT_TOKENS: Final[int] = 700


class BudgetExceeded(RuntimeError):
    """Raised when continuing would exceed the spend cap."""


@dataclass
class SpendTracker:
    """Tracks token usage against a hard USD cap."""

    max_usd: float
    price_per_mtok: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def spent_usd(self) -> float:
        """Cost so far. Input and output are billed differently in reality;
        this applies one rate to both, which overestimates - the safe direction
        for a cap."""
        return self.total_tokens / 1_000_000 * self.price_per_mtok

    def record(self, prompt: int | None, completion: int | None) -> None:
        self.calls += 1
        self.prompt_tokens += prompt or 0
        self.completion_tokens += completion or 0

    def check_room_for_another(self) -> None:
        """Raise if one more average-sized call could breach the cap."""
        if self.calls == 0:
            return
        projected = self.spent_usd + (self.total_tokens / self.calls) / 1_000_000 * self.price_per_mtok
        if projected > self.max_usd:
            raise BudgetExceeded(
                f"stopping: spent ${self.spent_usd:.4f} of ${self.max_usd:.2f} cap "
                f"after {self.calls} call(s); one more would project ${projected:.4f}"
            )

    def summary(self) -> str:
        return (
            f"{self.calls} call(s), {self.prompt_tokens:,} prompt + "
            f"{self.completion_tokens:,} completion tokens, "
            f"~${self.spent_usd:.4f} of ${self.max_usd:.2f} cap"
        )


class RenderRejected(ValueError):
    """Raised when a rendering does not faithfully express its blueprint."""


def label_rendering(blueprint: Blueprint, document: str) -> ResumeExtraction | JobExtraction:
    """Attach the blueprint's gold facts to one rendered document.

    Raises:
        RenderRejected: If any blueprint skill is absent from the text.
    """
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
        raise RenderRejected(f"rendering omitted {len(missing)} skill(s): {missing}")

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


def estimate_cost(renderings: int, price_per_mtok: float) -> str:
    """Pre-run cost estimate from assumed token counts."""
    tokens = renderings * (ESTIMATED_PROMPT_TOKENS + ESTIMATED_OUTPUT_TOKENS)
    usd = tokens / 1_000_000 * price_per_mtok
    return (
        f"{renderings} rendering(s) x ~{ESTIMATED_PROMPT_TOKENS + ESTIMATED_OUTPUT_TOKENS} "
        f"tokens = ~{tokens:,} tokens -> ~${usd:.4f} at ${price_per_mtok:.2f}/Mtok"
    )


def generate(
    blueprint_count: int,
    models: list[str],
    *,
    seed: int,
    temperature: float,
    tracker: SpendTracker,
) -> tuple[list[InstructExample], list[str]]:
    """Render every blueprint with every model, keeping only complete pairs."""
    pool = build_skill_pool(load_taxonomy(), load_alias_map())
    train_surfaces = pool.train_surface_forms
    blueprints = build_blueprints(blueprint_count, pool, seed=seed)

    accepted: dict[str, list[InstructExample]] = {}
    notes: list[str] = []

    for blueprint in blueprints:
        messages = render_prompt(blueprint)
        per_blueprint: list[InstructExample] = []

        for model in models:
            tracker.check_room_for_another()
            client = GatewayClient(GatewaySettings(model=model))
            try:
                result = client.chat(messages, temperature=temperature, max_tokens=1600)
            except Exception as exc:
                notes.append(f"{blueprint.blueprint_id} [{model}]: call failed: {exc}")
                break
            tracker.record(result.prompt_tokens, result.completion_tokens)

            document = normalize_text(result.text)
            try:
                extraction = label_rendering(blueprint, document)
            except (RenderRejected, ValueError) as exc:
                notes.append(f"{blueprint.blueprint_id} [{model}]: {exc}")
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

    examples = [e for pair in accepted.values() for e in pair]
    return examples, notes


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blueprints", type=int, default=15)
    parser.add_argument("--models", default="", help="Comma-separated gateway model IDs.")
    parser.add_argument("--seed", type=int, default=20260110)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--max-spend-usd", type=float, default=0.50)
    parser.add_argument("--price-per-mtok", type=float, default=FALLBACK_PRICE_PER_MTOK)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true", help="Estimate and show prompts; no API call.")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.dry_run:
        pool = build_skill_pool(load_taxonomy(), load_alias_map())
        blueprints = build_blueprints(args.blueprints, pool, seed=args.seed)
        renderings = args.blueprints * max(len(models), 2)
        print(f"blueprints      : {len(blueprints)} "
              f"({sum(1 for b in blueprints if not b.is_job)} resumes, "
              f"{sum(1 for b in blueprints if b.is_job)} jobs)")
        print(f"models          : {models or '(none given; assuming 2)'}")
        print(f"renderings       : {renderings}")
        print(f"cost estimate    : {estimate_cost(renderings, args.price_per_mtok)}")
        print(f"spend cap        : ${args.max_spend_usd:.2f}")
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

    print(f"pre-run estimate: {estimate_cost(args.blueprints * len(models), args.price_per_mtok)}")
    print(f"spend cap       : ${args.max_spend_usd:.2f}")
    print()

    tracker = SpendTracker(max_usd=args.max_spend_usd, price_per_mtok=args.price_per_mtok)
    try:
        examples, notes = generate(
            args.blueprints, models, seed=args.seed,
            temperature=args.temperature, tracker=tracker,
        )
    except BudgetExceeded as exc:
        print(f"BUDGET: {exc}", file=sys.stderr)
        return 1

    for example in examples:
        if not example.spans_are_consistent():
            print(f"{example.id}: inconsistent spans", file=sys.stderr)
            return 1

    written = write_jsonl(examples, args.out) if examples else 0
    pairs = len({e.tags.blueprint_id for e in examples})

    print(f"wrote {written} document(s) in {pairs} complete pair(s) -> {args.out}")
    print(f"spend: {tracker.summary()}")
    by_model: dict[str, int] = {}
    for example in examples:
        key = example.provenance.generator.requested_model
        by_model[key] = by_model.get(key, 0) + 1
    print(f"by model: {by_model}")
    if notes:
        print(f"\n{len(notes)} rejection(s)/note(s):")
        for note in notes[:15]:
            print(f"  - {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
