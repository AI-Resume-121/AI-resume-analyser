"""Regenerate surrogate-substituted resumes written before the D25 guard fix.

    python scripts/regenerate_surrogates.py            # check, then regenerate
    python scripts/regenerate_surrogates.py --check    # counts only, write nothing

Meant to be run by a person, because the corpus lives in ``data/external/``,
which the assistant may not read. Prints counts only, never text.

Before D25 the surrogate guard read aliases from ``display_forms_for()`` and
left 29 of 108 unprotected, so NER could substitute a skill such as ``CSharp``
as if it were an organisation. Outputs written before that fix are rebuilt
with the fixed guard.

Safety rules, enforced in this order:

1. If the existing surrogate file was written *after* the fix, nothing is done.
2. If **any** row in the existing surrogate file has ``human_cleared`` set,
   nothing is done. A person cleared that exact text; regenerating would change
   the text underneath the clearance, and copying the source's provenance would
   silently drop the flag. Re-clearing is a person's decision, not a script's.
3. Otherwise the old file is kept as ``real_resumes_surrogate.pre_d25.jsonl``
   in the same protected directory, the substitution is rebuilt with the
   fixed guard over the same number of rows, and ``human_cleared`` and
   ``local_only`` counts are compared before and after.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import PROJECT_ROOT  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402

LABEL_DIR = PROJECT_ROOT / "data" / "external" / "c0ldsmi1e" / "labeling"
TARGET = LABEL_DIR / "real_resumes_surrogate.jsonl"
BACKUP = LABEL_DIR / "real_resumes_surrogate.pre_d25.jsonl"
GUARD_SOURCE = PROJECT_ROOT / "app" / "parsing" / "surrogate.py"


def flags(path: Path) -> dict[str, int]:
    """Row, ``human_cleared`` and ``local_only`` counts. No text."""
    rows = read_jsonl(path)
    return {
        "rows": len(rows),
        "human_cleared": sum(1 for r in rows if getattr(r.provenance, "human_cleared", False)),
        "local_only": sum(1 for r in rows if getattr(r.provenance, "local_only", False)),
    }


def text_hashes(path: Path) -> dict[str, str]:
    """Per-row sha256 of the text, so changed rows can be counted, not shown."""
    return {r.id: hashlib.sha256(r.input.encode("utf-8")).hexdigest()
            for r in read_jsonl(path)}


def stamp(path: Path) -> str:
    """Format a file's modification time for the report."""
    return datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="minutes")


def main() -> int:
    """Check and regenerate. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Counts only; write nothing.")
    args = parser.parse_args()

    if not TARGET.exists():
        print("no surrogate output exists; nothing to regenerate")
        return 0
    before = flags(TARGET)
    written_before_fix = TARGET.stat().st_mtime < GUARD_SOURCE.stat().st_mtime
    print(f"surrogate file : rows {before['rows']}, human_cleared {before['human_cleared']}, "
          f"local_only {before['local_only']}")
    print(f"written        : {stamp(TARGET)}   guard fixed: {stamp(GUARD_SOURCE)}   "
          f"written before fix: {written_before_fix}")

    if not written_before_fix:
        print("\nwritten after the fix; nothing to do")
        return 0
    if before["human_cleared"]:
        print(f"\nREFUSED: {before['human_cleared']} row(s) are human_cleared. Regenerating "
              "would change text a person cleared and drop the flag. Decide per row first.")
        return 1
    if args.check:
        print("\n--check: would regenerate; nothing written")
        return 0

    old_hashes = text_hashes(TARGET)
    shutil.copy2(TARGET, BACKUP)
    print(f"\nkept the old file as {BACKUP.name} (same protected directory)")
    completed = subprocess.run(
        [sys.executable, "-I", str(PROJECT_ROOT / "scripts" / "surrogate_c0ldsmi1e.py"),
         "--count", str(before["rows"])],
        cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8",
    )
    if completed.returncode != 0:
        shutil.copy2(BACKUP, TARGET)
        print(f"regeneration failed (exit {completed.returncode}); old file restored")
        return completed.returncode

    after = flags(TARGET)
    new_hashes = text_hashes(TARGET)
    changed = sum(1 for k, v in new_hashes.items() if old_hashes.get(k) != v)
    print(f"regenerated    : rows {after['rows']}, human_cleared {after['human_cleared']}, "
          f"local_only {after['local_only']}")
    print(f"rows whose text changed with the fixed guard: {changed} of {after['rows']}")
    unchanged = after["human_cleared"] == before["human_cleared"]
    print(f"human_cleared unchanged: {unchanged}")
    print(f"local_only unchanged   : {after['local_only'] == before['local_only']}")
    return 0 if unchanged else 1


if __name__ == "__main__":
    raise SystemExit(main())
