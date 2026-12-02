"""Samples real resumes from the authorised corpus for hand-labelling.

    python scripts/sample_c0ldsmi1e_for_labeling.py --count 25
    python scripts/review_labels.py export \\
        --labels data/external/c0ldsmi1e/labeling/real_resumes.jsonl \\
        --review-dir data/external/c0ldsmi1e/labeling/review

Writes under ``data/external/`` (gitignored and dockerignored). Every document
is PII-scrubbed before being written, and every example is marked
``local_only``, so ``app.llm.guards.assert_no_local_only`` refuses to send it
to a hosted model.

Skill lists start **empty**. The corpus ships its own ``skills`` column, and
pre-filling from it would anchor the labeller toward those labels - which is
exactly the agreement this sample is meant to measure. The corpus skills are
kept alongside, unused, for that comparison after labelling.

This is a separate evaluation column. It is never merged into the frozen
60-example test split.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.llm.schema import ResumeExtraction  # noqa: E402
from app.parsing.normalizer import normalize_text  # noqa: E402
from app.parsing.pii_scrubber import scrub  # noqa: E402
from data.gen.generate_templated import RESUME_INSTRUCTION  # noqa: E402
from data.gen.instruct_schema import (  # noqa: E402
    ExampleTags,
    GenerationMethod,
    InstructExample,
    LabelSource,
    Provenance,
    TaskKind,
    dump_output,
    write_jsonl,
)

DATA_DIR = PROJECT_ROOT / "data" / "external" / "c0ldsmi1e"
OUT = DATA_DIR / "labeling" / "real_resumes.jsonl"
#: Corpus skills kept for the agreement measurement, separate from the labels.
REFERENCE_OUT = DATA_DIR / "labeling" / "corpus_skills.jsonl"

ATTRIBUTION = (
    "C0ldSmi1e/resume-dataset (Hugging Face), licence tag apache-2.0; origin and "
    "anonymisation not stated on the card. Authorised for this project by the "
    "project owner's instructor. Real resume text, PII-scrubbed locally, "
    "local_only: never sent to any API, never committed."
)

#: Length window: long enough to carry a skills section, short enough to label.
MIN_CHARS, MAX_CHARS = 1_500, 8_000


def main() -> int:
    """Write the labelling set. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--seed", type=int, default=29)
    args = parser.parse_args()

    path = DATA_DIR / "train.csv"
    if not path.exists():
        print(f"{path} missing. Run: python scripts/download_c0ldsmi1e.py", file=sys.stderr)
        return 2

    frame = pd.read_csv(path, usecols=["id", "category", "skills", "text"])
    frame = frame[frame["text"].astype(str).str.len().between(MIN_CHARS, MAX_CHARS)]

    # Spread across categories so one occupation cannot dominate 25 documents.
    categories = frame["category"].value_counts().head(min(args.count, 12)).index
    per_category, extra = divmod(args.count, len(categories))
    parts = [
        frame[frame["category"] == category].sample(
            n=min(per_category + (1 if i < extra else 0),
                  (frame["category"] == category).sum()),
            random_state=args.seed,
        )
        for i, category in enumerate(categories)
    ]
    sampled = pd.concat(parts)

    examples: list[InstructExample] = []
    references: list[dict] = []
    removed_total = 0

    for row in sampled.itertuples(index=False):
        result = scrub(normalize_text(str(row.text)))
        removed_total += result.total_removed
        examples.append(
            InstructExample(
                id=f"res-real-{row.id}",
                task=TaskKind.RESUME,
                instruction=RESUME_INSTRUCTION,
                input=result.text,
                output=dump_output(ResumeExtraction(skills=[], experience_years=None)),
                provenance=Provenance(
                    synthetic=False,
                    method=GenerationMethod.DJINNI_REAL,
                    label_source=LabelSource.UNLABELED,
                    note=ATTRIBUTION,
                    local_only=True,
                ),
                tags=ExampleTags(subset="real_resumes", difficulty="hard"),
            )
        )
        references.append(
            {"id": f"res-real-{row.id}", "category": row.category,
             "corpus_skills": str(row.skills)}
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(examples, OUT)
    import json

    REFERENCE_OUT.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in references) + "\n",
        encoding="utf-8",
    )

    print(f"wrote {len(examples)} resumes -> {OUT.relative_to(PROJECT_ROOT)}  [gitignored]")
    print(f"corpus skills kept separately -> {REFERENCE_OUT.relative_to(PROJECT_ROOT)}")
    print(f"PII items removed by scrubbing: {removed_total}")
    print(f"categories covered: {len(categories)}")
    print()
    print("Every example is marked local_only: the hosted-model path refuses them.")
    print("Skill lists are empty on purpose - labelling from the corpus column")
    print("would anchor you toward the labels whose agreement we want to measure.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
