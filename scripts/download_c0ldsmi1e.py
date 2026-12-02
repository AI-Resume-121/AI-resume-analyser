"""Downloads the instructor-authorised C0ldSmi1e/resume-dataset locally.

    python scripts/download_c0ldsmi1e.py

Destination is ``data/external/c0ldsmi1e/``, which is both gitignored and
dockerignored: the data is never committed and never enters an image. Only this
script is committed, so the corpus is reproducible without redistributing it.

Provenance, recorded as it actually stands:

* Hugging Face licence tag: ``apache-2.0`` (uploader-declared).
* Origin, collection method and anonymisation: **not stated on the card.**
* Authorised for this project by the project owner's instructor - see
  ``data/DATASET.md``.

The licence tag is the uploader's claim, not a verified grant, and an
instructor's authorisation covers academic use rather than the consent of
anyone whose resume is in the file. So the data is treated as containing real
personal information until a scan shows otherwise, and
``scripts/pii_scan_c0ldsmi1e.py`` measures that before any use.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from huggingface_hub import hf_hub_download  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402

REPO_ID = "C0ldSmi1e/resume-dataset"
DEST_DIR = PROJECT_ROOT / "data" / "external" / "c0ldsmi1e"
FILES = ("train.csv", "eval.csv", "README.md", "dataset_card.yaml")


def main() -> int:
    """Fetch the dataset files. Returns a process exit code."""
    argparse.ArgumentParser(description=__doc__).parse_args()

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    print(f"{REPO_ID} -> {DEST_DIR.relative_to(PROJECT_ROOT)}  [gitignored, dockerignored]")
    print()

    for filename in FILES:
        target = DEST_DIR / filename
        if target.exists():
            print(f"  already present: {filename}")
            continue
        try:
            cached = hf_hub_download(
                repo_id=REPO_ID, filename=filename, repo_type="dataset"
            )
        except Exception as exc:
            print(f"  FAILED {filename}: {exc}", file=sys.stderr)
            continue
        shutil.copyfile(cached, target)
        print(f"  wrote {filename} ({target.stat().st_size / 1024:,.0f} KB)")

    print()
    print("Next: python scripts/pii_scan_c0ldsmi1e.py")
    print("Nothing from this corpus may be sent to any API before that scan is read.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
