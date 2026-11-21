"""Generates free-written resume/JD examples via the LLM gateway.

    python -m data.gen.generate_freeform --count 150 --out data/instruct/raw/freeform.jsonl
    python -m data.gen.generate_freeform --count 4 --dry-run   # prompt only, no API call

Requires AICREDITS_* in .env and an allowlisted provider. See
``docs/aicredits_rights_query.md`` for the output-rights position.

**The model is never asked for character offsets.** It quotes an evidence
snippet, and offsets are computed locally by searching the normalised document.
Language models cannot count characters reliably, so asking for offsets would
produce confidently wrong numbers; searching for a quote either succeeds exactly
or fails loudly, and a failure rejects the example rather than poisoning the
dataset.

Labels produced here are MODEL_PREFILLED, not ground truth. They must be
human-corrected before any of them backs a reported number.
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
import random
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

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
from app.skills.resolver import build_concept_index
from app.skills.taxonomy import load_taxonomy
from data.gen.fact_checks import experience_years_supported
from data.gen.gateway_client import GatewayClient, GatewayError, extract_json_block
from data.gen.placeholders import PROMPT_RULES, describe_violations, violations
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

DEFAULT_OUT: Final[Path] = PROJECT_ROOT / "data" / "instruct" / "raw" / "freeform.jsonl"

#: Output budget per call. The ledger charges the full budget as the worst
#: case before each call, so this bounds the per-call cost.
MAX_OUTPUT_TOKENS: Final[int] = 2048
ESTIMATED_PROMPT_TOKENS: Final[int] = 400
ESTIMATED_OUTPUT_TOKENS: Final[int] = 1800

SYSTEM_PROMPT: Final[str] = (
    "You write realistic synthetic recruitment documents for an academic dataset. "
    "All people, companies and institutions you invent must be fictional. "
    "You always reply with a single JSON object and no other text."
)

_RESUME_PROMPT: Final[str] = """\
Write ONE realistic resume for a {seniority} {role}, then label it.

Requirements for the resume text:
- Write it as prose and short bullet-free lines, the way a real resume reads.
- Use section headings of your own choosing (they will not all be standard).
- Include a contact line with a FICTIONAL name, email and phone number.
- State employment with explicit year ranges, e.g. "(2021 - 2024)".
- Mention roughly {skill_count} technical skills. Write some of them the way
  people abbreviate them in practice ({alias_examples}).
- Include at least one quantified achievement (a number with a unit).
- Vary the layout. Do NOT produce a tidy template.

Then label what you wrote. Reply with exactly this JSON shape:

{{
  "document": "<the full resume text>",
  "skills": [
    {{"name": "<skill as written in the document>",
      "evidence_text": "<a short EXACT quote from the document containing it>"}}
  ],
  "experience_years": <total years implied by the year ranges, a number>,
  "education": [
    {{"degree": "<e.g. B.Tech>", "field": "<e.g. Computer Science>",
      "institution": "<fictional>", "year": <year>}}
  ]
}}

Rules for labels:
- "evidence_text" must appear VERBATIM in "document". Copy it, do not retype it.
- Make each "evidence_text" long enough to be unique in the document.
- List every skill mention, including repeats in different sections.
- "experience_years" must follow from the year ranges you wrote. Do not invent it.

{placeholder_rules}
"""

_JOB_PROMPT: Final[str] = """\
Write ONE realistic job description for a {seniority} {role}, then label it.

Requirements for the job description text:
- Include an intro, responsibilities, and requirements.
- Mark some skills as hard requirements and others as preferred, using natural
  cue wording of your own choosing (not always "Required:" / "Preferred:").
- Mention roughly {skill_count} technical skills, some abbreviated the way
  people write them in practice ({alias_examples}).
- State a years-of-experience requirement and an education requirement.
- Vary the layout. Do NOT produce a tidy template.

Then label what you wrote. Reply with exactly this JSON shape:

{{
  "document": "<the full job description text>",
  "skills": [
    {{"name": "<skill as written in the document>",
      "evidence_text": "<a short EXACT quote from the document containing it>",
      "requirement": "must_have" | "nice_to_have",
      "cue": "<the cue wording that makes it must_have or nice_to_have>"}}
  ],
  "experience_years_required": <number>,
  "education_required": [
    {{"degree": "<e.g. B.Tech>", "field": "<e.g. Computer Science>"}}
  ]
}}

Rules for labels:
- "evidence_text" must appear VERBATIM in "document". Copy it, do not retype it.
- Make each "evidence_text" long enough to be unique in the document.
- Every skill must be classified must_have or nice_to_have.

{placeholder_rules}
"""

_ROLES: Final[tuple[str, ...]] = (
    "Backend Developer", "Frontend Developer", "Full Stack Developer",
    "Data Analyst", "Machine Learning Engineer", "DevOps Engineer",
    "Data Engineer", "QA Automation Engineer", "Mobile Developer",
    "Site Reliability Engineer", "NLP Engineer", "Cloud Engineer",
)
_SENIORITIES: Final[tuple[str, ...]] = ("entry-level", "junior", "mid-level", "senior")


class RejectedExample(ValueError):
    """Raised when a generation cannot be turned into a valid labelled example."""


def _locate(document: str, quote: str) -> tuple[int, int]:
    """Locate a model-quoted snippet; reject the example if it is not there."""
    try:
        return locate_span(document, quote)
    except SpanNotFound as exc:
        raise RejectedExample(str(exc)) from exc


def _build_resume_example(payload: dict[str, Any], document: str) -> ResumeExtraction:
    """Convert a model payload into a validated ResumeExtraction."""
    index = build_concept_index(load_taxonomy(), load_alias_map())
    sections = segment_sections(document)

    skills: list[ExtractedSkill] = []
    for entry in payload.get("skills", []):
        name = str(entry.get("name", "")).strip()
        quote = str(entry.get("evidence_text", "")).strip()
        if not name or not quote:
            raise RejectedExample("skill entry missing name or evidence_text")
        start, end = _locate(document, quote)
        skills.append(
            ExtractedSkill(
                name=name,
                canonical_id=index.resolve(name),
                evidence_span=EvidenceSpan(start=start, end=end, text=document[start:end]),
                section=section_for_offset(sections, start),
            )
        )

    return ResumeExtraction(
        skills=skills,
        experience_years=payload.get("experience_years"),
        education=[EducationEntry(**entry) for entry in payload.get("education", [])],
    )


def _build_job_example(payload: dict[str, Any], document: str) -> JobExtraction:
    """Convert a model payload into a validated JobExtraction."""
    index = build_concept_index(load_taxonomy(), load_alias_map())
    sections = segment_sections(document)

    skills: list[ExtractedSkill] = []
    for entry in payload.get("skills", []):
        name = str(entry.get("name", "")).strip()
        quote = str(entry.get("evidence_text", "")).strip()
        raw_requirement = str(entry.get("requirement", "")).strip().lower()
        if raw_requirement not in {"must_have", "nice_to_have"}:
            raise RejectedExample(f"bad requirement value {raw_requirement!r}")
        if not name or not quote:
            raise RejectedExample("skill entry missing name or evidence_text")
        start, end = _locate(document, quote)
        skills.append(
            ExtractedSkill(
                name=name,
                canonical_id=index.resolve(name),
                evidence_span=EvidenceSpan(start=start, end=end, text=document[start:end]),
                section=section_for_offset(sections, start),
                requirement=Requirement(raw_requirement),
                cue=(str(entry.get("cue")).strip() or None) if entry.get("cue") else None,
            )
        )

    return JobExtraction(
        skills=skills,
        experience_years_required=payload.get("experience_years_required"),
        education_required=[
            EducationEntry(**entry) for entry in payload.get("education_required", [])
        ],
    )


def build_prompt(rng: random.Random, *, is_job: bool, alias_examples: str) -> list[dict[str, str]]:
    """Construct the chat messages for one generation."""
    template = _JOB_PROMPT if is_job else _RESUME_PROMPT
    user = template.format(
        seniority=rng.choice(_SENIORITIES),
        role=rng.choice(_ROLES),
        skill_count=rng.randint(6, 12),
        alias_examples=alias_examples,
        placeholder_rules=PROMPT_RULES,
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def generate(
    count: int, *, model: str, seed: int = 20260102, temperature: float = 0.95,
    ledger: SpendLedger, price: ModelPrice, guard: RunGuard | None = None,
) -> tuple[list[InstructExample], list[str]]:
    """Generate ``count`` free-written examples from ``model``.

    Returns:
        ``(examples, rejections)`` - rejections are human-readable reasons, which
        are summarised in DATASET.md so the yield rate is documented rather than
        hidden.
    """
    rng = random.Random(seed)
    guard = guard or RunGuard()
    client = GatewayClient(GatewaySettings(model=model), purpose="training")
    pool = build_skill_pool(load_taxonomy(), load_alias_map())
    train_surfaces = pool.train_surface_forms
    alias_samples = [s.surface for s in pool.train if s.is_alias]

    examples: list[InstructExample] = []
    rejections: list[str] = []
    nulled: list[str] = []

    for index in range(count):
        is_job = index % 2 == 1
        alias_examples = ", ".join(rng.sample(alias_samples, k=min(4, len(alias_samples))))
        messages = build_prompt(rng, is_job=is_job, alias_examples=alias_examples)

        ledger.assert_room_for(
            price,
            max_prompt_tokens=ESTIMATED_PROMPT_TOKENS,
            max_output_tokens=MAX_OUTPUT_TOKENS,
        )
        guard.before_call()
        try:
            result = client.chat(
                messages, temperature=temperature, max_tokens=MAX_OUTPUT_TOKENS
            )
            guard.success()
            if not result.cached:
                ledger.record(
                    script="generate_freeform",
                    model=result.served_model,
                    price=price,
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                )
            payload = extract_json_block(result.text)
            if not isinstance(payload, dict):
                raise RejectedExample("response JSON is not an object")

            raw_document = str(payload.get("document", "")).strip()
            if not raw_document:
                raise RejectedExample("empty document")
            found = violations(normalize_text(raw_document))
            if found:
                raise RejectedExample(
                    f"unsafe contact details ({describe_violations(found)})"
                )

            # Normalise FIRST, then compute every offset against the normalised
            # text, so spans index the same string the rest of the pipeline uses.
            document = normalize_text(raw_document)

            extraction: ResumeExtraction | JobExtraction = (
                _build_job_example(payload, document)
                if is_job
                else _build_resume_example(payload, document)
            )
            if not extraction.skills:
                raise RejectedExample("no skills labelled")

            # An unsupported number teaches the model to invent one, which is
            # exactly what the hallucination metric measures. None is the
            # correct label when the document gives no basis.
            claimed = (
                extraction.experience_years_required
                if is_job
                else extraction.experience_years
            )
            if not experience_years_supported(document, claimed):
                nulled.append(f"{index}: experience_years {claimed} unsupported -> None")
                if is_job:
                    extraction = extraction.model_copy(
                        update={"experience_years_required": None}
                    )
                else:
                    extraction = extraction.model_copy(
                        update={"experience_years": None}
                    )

        except BudgetExceeded:
            # A spend stop must never be recorded as a mere rejection and
            # looped past: that would keep spending after the guard fired.
            raise
        except GatewayError as exc:
            # A transport or API failure is evidence of an outage, so it counts
            # toward the consecutive-failure limit.
            rejections.append(f"{index}: {type(exc).__name__}: {exc}")
            guard.failure(exc)
            continue
        except Exception as exc:
            # A document that fails validation is an ordinary, expected outcome,
            # not an outage. Counting it toward the failure streak would abort a
            # healthy run after three unlucky documents in a row.
            rejections.append(f"{index}: {type(exc).__name__}: {exc}")
            guard.success()
            continue

        unseen = sum(
            1 for s in extraction.skills if canonical_form(s.name) not in train_surfaces
        )
        examples.append(
            InstructExample(
                id=f"{'jd' if is_job else 'res'}-free-{index:05d}",
                task=TaskKind.JOB if is_job else TaskKind.RESUME,
                instruction=JOB_INSTRUCTION if is_job else RESUME_INSTRUCTION,
                input=document,
                output=dump_output(extraction),
                provenance=Provenance(
                    synthetic=True,
                    method=GenerationMethod.FREEFORM_GATEWAY,
                    label_source=LabelSource.MODEL_PREFILLED,
                    human_verified=False,
                    generator=GeneratorInfo(
                        gateway="aicredits",
                        model=result.served_model,
                        requested_model=result.requested_model,
                        generated_date=result.generated_date,
                        temperature=temperature,
                    ),
                ),
                tags=ExampleTags(
                    subset="freeform",
                    difficulty="hard",
                    unseen_skill_count=unseen,
                ),
            )
        )

    rejections.extend(nulled)
    return examples, rejections


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash-1017",
                        help="Teacher model. Must be allowlisted for training data.")
    parser.add_argument("--max-calls", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260102)
    parser.add_argument("--temperature", type=float, default=0.95)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--cap-inr", type=Decimal, default=DEFAULT_CAP_INR,
                        help="Cumulative cap across ALL runs, not per run.")
    parser.add_argument("--overhead-inr", type=Decimal, default=DEFAULT_PER_CALL_OVERHEAD_INR)
    parser.add_argument("--prompt-inr-per-mtok", type=Decimal, default=None)
    parser.add_argument("--completion-inr-per-mtok", type=Decimal, default=None)
    parser.add_argument("--prompt-usd-per-mtok", type=Decimal, default=None)
    parser.add_argument("--completion-usd-per-mtok", type=Decimal, default=None)
    parser.add_argument("--usd-to-inr", type=Decimal, default=DEFAULT_USD_TO_INR)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the prompts that would be sent and exit. Makes no API call.",
    )
    args = parser.parse_args()

    if args.dry_run:
        rng = random.Random(args.seed)
        for index in range(min(args.count, 2)):
            messages = build_prompt(rng, is_job=index % 2 == 1, alias_examples="K8s, JS, AWS, ML")
            print("=" * 72)
            print(json.dumps(messages, indent=2)[:4000])
        return

    if args.prompt_inr_per_mtok is not None and args.completion_inr_per_mtok is not None:
        price = ModelPrice.from_inr_per_mtok(
            args.prompt_inr_per_mtok, args.completion_inr_per_mtok
        )
    elif args.prompt_usd_per_mtok is not None and args.completion_usd_per_mtok is not None:
        price = ModelPrice.from_usd_per_mtok(
            args.prompt_usd_per_mtok, args.completion_usd_per_mtok,
            usd_to_inr=args.usd_to_inr,
        )
    else:
        # Calibrated against the dashboard; see spend_ledger.CALIBRATED_*.
        price = ModelPrice.from_inr_per_mtok(
            CALIBRATED_PROMPT_INR_PER_MTOK, CALIBRATED_COMPLETION_INR_PER_MTOK
        )

    ledger = SpendLedger(cap_inr=args.cap_inr, per_call_overhead_inr=args.overhead_inr)
    print(f"price  : {price.describe()}")
    print(f"{ledger.summary()}")
    print()

    try:
        examples, rejections = generate(
            args.count, model=args.model, seed=args.seed,
            temperature=args.temperature, ledger=ledger, price=price,
            guard=RunGuard(max_calls=args.max_calls),
        )
    except BudgetExceeded as exc:
        print(f"BUDGET STOP: {exc}")
        print(f"{ledger.summary()}")
        raise SystemExit(1) from exc

    for example in examples:
        if not example.spans_are_consistent():
            raise SystemExit(f"example {example.id} has inconsistent spans - bug in _locate")

    written = write_jsonl(examples, args.out)
    print(f"wrote {written} examples to {args.out}")
    print(f"{ledger.summary()}")
    print(f"rejected {len(rejections)} of {args.count} "
          f"({len(rejections) / max(args.count, 1):.0%} rejection rate)")
    for reason in rejections[:10]:
        print(f"  - {reason}")
    print()
    print("Labels are MODEL_PREFILLED. They are not ground truth until corrected")
    print("by a human - see data/instruct/REVIEW_CHECKLIST.md.")


if __name__ == "__main__":
    main()
