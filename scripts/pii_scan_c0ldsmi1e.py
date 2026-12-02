"""Measures personal information in the instructor-authorised resume corpus.

    python scripts/pii_scan_c0ldsmi1e.py --sample 600

The dataset card states neither origin nor anonymisation, so the data is
treated as containing real personal information until measured. This runs the
project's detectors over a sample and reports per-rule rates.

**No resume text is printed.** The report records counts, per-rule rates and
character-class silhouettes (letters -> ``a``, digits -> ``9``), so neither the
terminal nor the committed report can leak what was found. It also measures how
much each rule removes, because a scrubber that strips half a document is not a
usable mitigation even when it is thorough.

Person names are the gap the regex rules cannot close, so this additionally
estimates them structurally: a short leading line with two or three
capitalised words, which is how a resume almost always opens.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.parsing.normalizer import normalize_text  # noqa: E402
from app.parsing.pii_scrubber import contains_pii, scrub  # noqa: E402

DATA_DIR = PROJECT_ROOT / "data" / "external" / "c0ldsmi1e"
REPORT_PATH = DATA_DIR / "PII_SCAN.md"
TEXT_COLUMN = "text"

#: A resume's opening name line: two or three capitalised words, short, no
#: digits. A structural proxy, since no regex finds arbitrary names.
_NAME_LINE_RE = re.compile(r"^[A-Z][a-z'-]{1,20}(?: [A-Z][a-z'.-]{1,20}){1,2}$")

#: Street addresses, which the scrubber does not currently target.
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][\w.'-]*(?:\s+[A-Z][\w.'-]*){0,3}\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way|Suite|Apt)\b",
    re.IGNORECASE,
)
_POSTCODE_RE = re.compile(r"\b[A-Z]{2}\s?\d{5}(?:-\d{4})?\b|\b\d{6}\b")


def silhouette(text: str, limit: int = 32) -> str:
    """Character-class sketch of a match: letters -> a, digits -> 9."""
    return re.sub(r"\d", "9", re.sub(r"[A-Za-z]", "a", text))[:limit]


def main() -> int:
    """Run the scan and write the report. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=int, default=600)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    path = DATA_DIR / "train.csv"
    if not path.exists():
        print(f"{path} missing. Run: python scripts/download_c0ldsmi1e.py", file=sys.stderr)
        return 2

    frame = pd.read_csv(path, usecols=["id", TEXT_COLUMN])
    total = len(frame)
    if args.sample < total:
        frame = frame.sample(n=args.sample, random_state=args.seed)

    hits: Counter[str] = Counter()
    shapes: dict[str, list[str]] = {}
    name_lines = addresses = postcodes = 0
    removal_ratios: list[float] = []
    scanned = 0

    for raw in frame[TEXT_COLUMN]:
        if not isinstance(raw, str) or not raw.strip():
            continue
        scanned += 1
        document = normalize_text(raw)

        for rule, count in contains_pii(document).items():
            hits[rule] += 1
            shapes.setdefault(rule, [])

        # Structural name estimate: a short capitalised opening line.
        for line in document.split("\n")[:4]:
            stripped = line.strip()
            if 4 <= len(stripped) <= 42 and _NAME_LINE_RE.match(stripped):
                name_lines += 1
                if len(shapes.setdefault("name_line", [])) < 8:
                    shapes["name_line"].append(silhouette(stripped))
                break

        if _ADDRESS_RE.search(document):
            addresses += 1
            match = _ADDRESS_RE.search(document)
            if match and len(shapes.setdefault("address", [])) < 8:
                shapes["address"].append(silhouette(match.group()))
        if _POSTCODE_RE.search(document):
            postcodes += 1

        scrubbed = scrub(document)
        if document:
            removal_ratios.append(1 - len(scrubbed.text) / len(document))

    rows: list[tuple[str, int]] = sorted(hits.items(), key=lambda kv: -kv[1])
    rows += [
        ("person name (structural estimate)", name_lines),
        ("street address", addresses),
        ("postal code", postcodes),
    ]

    print(f"corpus rows : {total:,}")
    print(f"scanned     : {scanned:,}")
    print()
    for rule, count in rows:
        print(f"  {rule:36} {count:5,} docs  ({count / max(scanned, 1):6.2%})")
    mean_removal = sum(removal_ratios) / max(len(removal_ratios), 1)
    print()
    print(f"  mean text removed by scrubbing : {mean_removal:.2%}")
    print(f"  worst-case document            : {max(removal_ratios, default=0):.2%}")

    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# C0ldSmi1e/resume-dataset - PII scan",
        "",
        f"Generated: {timestamp}",
        f"Corpus rows: **{total:,}**   Documents scanned: **{scanned:,}** "
        f"(seed {args.seed})",
        "",
        "The dataset card states neither origin nor anonymisation, so this corpus",
        "is treated as containing real personal information until measured.",
        "",
        "| Signal | Documents | Rate |",
        "| --- | --- | --- |",
    ]
    lines += [
        f"| {rule} | {count:,} | {count / max(scanned, 1):.2%} |" for rule, count in rows
    ]
    lines += [
        "",
        f"Mean share of each document removed by scrubbing: **{mean_removal:.2%}**",
        f"(worst case {max(removal_ratios, default=0):.2%}).",
        "",
        "## Shape examples",
        "",
        "Character-class silhouettes only (letters -> `a`, digits -> `9`). No",
        "matched text is recorded, so this report cannot leak what it found.",
        "",
    ]
    for rule, examples in sorted(shapes.items()):
        if examples:
            lines.append(f"- `{rule}`: " + ", ".join(f"`{e}`" for e in examples[:6]))
    lines += [
        "",
        "## Interpretation",
        "",
        "The person-name figure is a structural estimate - a short capitalised",
        "opening line - not a detector result. No regex finds arbitrary personal",
        "names, so this is a floor, not a ceiling.",
        "",
        "Rates at this level mean the corpus is **not** de-identified. Treatment",
        "is recorded in `data/DATASET.md`.",
    ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nreport: {REPORT_PATH.relative_to(PROJECT_ROOT)}  [gitignored]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
