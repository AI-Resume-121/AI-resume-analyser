"""Samples real Djinni CVs for hand-labelling, stratified by role.

    python scripts/sample_djinni_for_labeling.py --count 25
    python scripts/review_labels.py export \\
        --labels data/external/djinni/labeling/real_cvs.jsonl \\
        --review-dir data/external/djinni/labeling/review

Everything is written under data/external/ (gitignored). Real CVs and labels
that quote them are never committed and never sent to any API.

Skill lists start EMPTY. Pre-filling them from any extractor would anchor the
labeller toward that extractor and bias the very comparison these labels exist
to make. ``experience_years`` is pre-filled from the platform's own field
because it is dataset metadata, not a system output.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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

CV_FILE = PROJECT_ROOT / "data" / "external" / "djinni" / "candidate_profiles_en.parquet"
OUT = PROJECT_ROOT / "data" / "external" / "djinni" / "labeling" / "real_cvs.jsonl"

#: Non-engineering categories excluded: skill extraction is scoped to technical
#: roles, and the taxonomy and alias map are built for them.
NON_TECH_KEYWORDS = frozenset(
    {"Design", "Marketing", "Project Manager", "Sales", "HR", "Recruiter",
     "Lead Generation", "Support", "Product Manager", "Business Analyst",
     "Copywriter", "SEO", "Artist", "Other"}
)

#: The platform top-codes experience: 11.0 means "more than 10", not eleven.
TOP_CODED_YEARS = 11.0

ATTRIBUTION = (
    "Djinni Recruitment Dataset (lang-uk), MIT licence. Real anonymised CV; "
    "PII-scrubbed locally. Not for redistribution in this repository."
)


def sample(count: int, *, seed: int) -> pd.DataFrame:
    """Draw ``count`` CVs, spread evenly over the most common technical roles."""
    frame = pd.read_parquet(CV_FILE, columns=["id", "Primary Keyword", "Experience Years", "CV"])
    frame = frame[~frame["Primary Keyword"].isin(NON_TECH_KEYWORDS)]
    # Very short profiles carry too few skills to be informative to label.
    frame = frame[frame["CV"].str.len().between(400, 2500)]

    roles = frame["Primary Keyword"].value_counts().head(min(count, 12)).index
    per_role, extra = divmod(count, len(roles))
    parts = [
        frame[frame["Primary Keyword"] == role].sample(
            n=per_role + (1 if index < extra else 0), random_state=seed
        )
        for index, role in enumerate(roles)
    ]
    return pd.concat(parts)


def main() -> int:
    """Write the labelling set. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    if not CV_FILE.exists():
        print("CV corpus missing - run: python scripts/download_djinni.py --cvs")
        return 2

    examples: list[InstructExample] = []
    for row in sample(args.count, seed=args.seed).itertuples(index=False):
        text = scrub(normalize_text(row.CV)).text
        years = float(row[2])
        examples.append(
            InstructExample(
                id=f"res-djinni-{row.id}",
                task=TaskKind.RESUME,
                instruction=RESUME_INSTRUCTION,
                input=text,
                output=dump_output(
                    ResumeExtraction(
                        skills=[],
                        # Top-coded values are not exact durations; leave unset.
                        experience_years=None if years >= TOP_CODED_YEARS else years,
                    )
                ),
                provenance=Provenance(
                    synthetic=False,
                    method=GenerationMethod.DJINNI_REAL,
                    label_source=LabelSource.UNLABELED,
                    note=ATTRIBUTION,
                ),
                tags=ExampleTags(subset="djinni_real", seniority=None, difficulty="hard"),
            )
        )

    write_jsonl(examples, OUT)
    roles = sorted({e.id for e in examples})
    print(f"wrote {len(examples)} real CVs to {OUT.relative_to(PROJECT_ROOT)}  [gitignored]")
    print(f"  ids: {len(roles)} unique")
    print("Skill lists are empty on purpose - label them by hand, unanchored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
