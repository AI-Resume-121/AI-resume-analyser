"""Checks empirically whether the Djinni CV corpus is actually anonymised.

    python scripts/pii_scan_djinni.py --sample 2000

The dataset card says the CVs are anonymised but does not say how. "Advertised
as anonymised" is a claim, not evidence, so this script measures it: it samples
rows, runs the structured-PII detectors over them, and reports per-rule hit
rates with redacted examples.

Writes a report to data/external/djinni/PII_SCAN.md whose findings are
summarised in data/DATASET.md. Prints no raw matched content - only counts and
character-class silhouettes - so the report itself cannot leak what it found.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.parsing.normalizer import normalize_text  # noqa: E402
from app.parsing.pii_scrubber import contains_pii  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "external" / "djinni"
CV_FILE = DATA_DIR / "candidate_profiles_en.parquet"
REPORT_PATH = DATA_DIR / "PII_SCAN.md"

#: The column holding CV text, per the dataset card.
CV_COLUMN = "CV"


def silhouette(matched: str) -> str:
    """Return a character-class sketch of a match, not the match itself.

    ``"a.b@x.com"`` becomes ``"aAa@a.a"``-style shape information. Enough to
    confirm a detector fired on something real; not enough to identify anyone.
    """
    sketch = re.sub(r"[A-Za-z]", "a", matched)
    sketch = re.sub(r"\d", "9", sketch)
    return sketch[:40]


def scan(sample_size: int, *, seed: int = 7) -> tuple[Counter[str], int, list[str]]:
    """Scan a random sample of CVs for structured PII.

    Returns:
        ``(per_rule_document_counts, documents_scanned, silhouette_examples)``.
    """
    if not CV_FILE.exists():
        raise SystemExit(
            f"{CV_FILE.relative_to(PROJECT_ROOT)} not found. "
            "Run: python scripts/download_djinni.py --cvs"
        )

    frame = pd.read_parquet(CV_FILE, columns=[CV_COLUMN])
    total_rows = len(frame)
    if sample_size < total_rows:
        frame = frame.sample(n=sample_size, random_state=seed)

    hits: Counter[str] = Counter()
    examples: list[str] = []
    scanned = 0

    for raw in frame[CV_COLUMN]:
        if not isinstance(raw, str) or not raw.strip():
            continue
        scanned += 1
        found = contains_pii(normalize_text(raw))
        for rule in found:
            hits[rule] += 1
        if found and len(examples) < 12:
            rule = next(iter(found))
            examples.append(f"{rule}: shape {silhouette(raw[:200])!r}")

    print(f"corpus rows   : {total_rows:,}")
    print(f"documents     : {scanned:,} scanned")
    return hits, scanned, examples


def write_report(hits: Counter[str], scanned: int, examples: list[str]) -> None:
    """Write the markdown report."""
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Djinni CV corpus - PII scan",
        "",
        f"Generated: {timestamp}",
        f"Documents scanned: **{scanned:,}**",
        "",
        "The dataset card states the CVs are anonymised but does not describe the",
        "method. This report measures what the structured-PII detectors in",
        "`app/parsing/pii_scrubber.py` actually find.",
        "",
        "| Rule | Documents with >=1 hit | Rate |",
        "| --- | --- | --- |",
    ]
    for rule, count in hits.most_common():
        lines.append(f"| `{rule}` | {count:,} | {count / max(scanned, 1):.2%} |")
    if not hits:
        lines.append("| _(none)_ | 0 | 0.00% |")

    lines += [
        "",
        "## Shape examples",
        "",
        "Character-class silhouettes only (letters -> `a`, digits -> `9`). Raw",
        "matched text is deliberately not recorded, so this report cannot leak",
        "what it detected.",
        "",
    ]
    lines += [f"- `{example}`" for example in examples] or ["- _(none)_"]
    lines += [
        "",
        "## Interpretation",
        "",
        "These detectors find *structured* identifiers - emails, phone numbers,",
        "URLs, explicit age/gender statements. They do not find free-form personal",
        "names, so a 0% rate here is evidence of de-identification but not proof",
        "of it.",
        "",
        "Regardless of the result, `app/parsing/pii_scrubber.scrub()` runs over",
        "every document from this corpus before it reaches the scorer, the",
        "embedder, or any prompt.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nreport written: {REPORT_PATH.relative_to(PROJECT_ROOT)}")


def main() -> int:
    """Run the scan. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=2000)
    args = parser.parse_args()

    hits, scanned, examples = scan(args.sample)

    print()
    for rule, count in hits.most_common():
        print(f"  {rule:22} {count:6,} docs  ({count / max(scanned, 1):6.2%})")
    if not hits:
        print("  no structured PII detected")

    write_report(hits, scanned, examples)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
