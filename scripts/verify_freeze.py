"""Recompute the D26 freeze hashes and report which files still match.

    python scripts/verify_freeze.py               # check every pinned file
    python scripts/verify_freeze.py --derive-lf   # print the LF table (provenance)

D26 pins each frozen file by the first 16 hex digits of a sha256. Hashes are
taken with CRLF normalised to LF on read, so the result is the same on a clean
clone on any OS: git stores LF (``* text=auto``) and a Windows checkout writes
CRLF, and neither may change the answer.

The original D26 table was hashed over this Windows working tree's raw bytes,
before the normalising rule existed. ``--derive-lf`` produces the LF table
only after checking that every file's raw bytes still give the originally
recorded hash, so the LF values descend from the freeze rather than from
whatever is on disk today.

Prints paths and hashes only; never file content. Exit code 0 when every
present file matches, 1 otherwise. A gitignored input (the ESCO CSV) that is
absent is reported as missing, not as a mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DECISIONS = PROJECT_ROOT / "docs" / "decisions.md"
RAW_TABLE = "| file | sha256 (16) |"
LF_TABLE = "| file | sha256 (16), CRLF normalised to LF |"
ROW = re.compile(r"^\| `([^`]+)`[^|]*\| `([0-9a-f]{16})` \|\s*$")


def lf_hash(data: bytes) -> str:
    """sha256 (16 hex) with every CRLF read as LF."""
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()[:16]


def raw_hash(data: bytes) -> str:
    """Return a short SHA-256 fingerprint of raw bytes."""
    return hashlib.sha256(data).hexdigest()[:16]


def table(text: str, header: str) -> list[tuple[str, str]]:
    """``(path, hash)`` rows of the markdown table under ``header`` in D26."""
    d26 = text[text.index("## D26"):]
    if header not in d26:
        return []
    rows = []
    for line in d26[d26.index(header):].splitlines()[2:]:
        match = ROW.match(line)
        if not match:
            break
        rows.append((match.group(1), match.group(2)))
    return rows


def check(rows: list[tuple[str, str]], root: Path, hasher) -> tuple[int, int, int, list[str]]:
    """Returns ``(matched, mismatched, missing, report lines)``."""
    matched = mismatched = missing = 0
    lines = []
    for path, recorded in rows:
        file = root / path
        if not file.exists():
            missing += 1
            lines.append(f"  MISSING   {path}")
            continue
        actual = hasher(file.read_bytes())
        if actual == recorded:
            matched += 1
            lines.append(f"  ok        {path}  {actual}")
        else:
            mismatched += 1
            lines.append(f"  MISMATCH  {path}  recorded {recorded}  now {actual}")
    return matched, mismatched, missing, lines


def main(argv: list[str] | None = None) -> int:
    """Run the verify freeze command-line workflow."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--derive-lf", action="store_true")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args(argv)
    text = (args.root / "docs" / "decisions.md").read_text(encoding="utf-8")

    if args.derive_lf:
        rows = table(text, RAW_TABLE)
        matched, mismatched, missing, lines = check(rows, args.root, raw_hash)
        if mismatched or missing:
            print("\n".join(lines))
            print("refusing: raw bytes no longer give the recorded hashes")
            return 1
        print(LF_TABLE)
        print("|---|---|")
        for path, _ in rows:
            print(f"| `{path}` | `{lf_hash((args.root / path).read_bytes())}` |")
        return 0

    rows = table(text, LF_TABLE)
    if not rows:
        print("D26 has no LF-normalised hash table")
        return 1
    matched, mismatched, missing, lines = check(rows, args.root, lf_hash)
    print("\n".join(lines))
    print(f"\n{matched} match, {mismatched} mismatch, {missing} missing, of {len(rows)} pinned")
    return 0 if mismatched == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
