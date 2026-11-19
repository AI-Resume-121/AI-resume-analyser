"""Downloads the Djinni recruitment corpora into data/external/ (gitignored).

    python scripts/download_djinni.py            # both corpora
    python scripts/download_djinni.py --jobs     # job descriptions only

The data is MIT-licensed but is NOT committed: it is large, and it is not ours
to re-host. Only this script is committed, so the corpus is reproducible from
the repo without redistributing it.

Provenance (recorded in data/DATASET.md):
    Djinni Recruitment Dataset, published by lang-uk. Data provided by the
    Djinni IT job platform (2020-2023), CVs anonymised before release.
    Paper: "Introducing the Djinni Recruitment Dataset: A Corpus of Anonymized
    CVs and Job Postings", UNLP @ LREC-COLING 2024. Licence: MIT.

Known limitation: the corpus is Ukrainian IT market, 2020-2023. It is skewed by
geography, industry and period, and that is documented as a limitation rather
than smoothed over.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from huggingface_hub import hf_hub_download  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402

DEST_DIR = PROJECT_ROOT / "data" / "external" / "djinni"

#: (repo_id, filename, local_name). Verified against the HF dataset API.
CORPORA: tuple[tuple[str, str, str], ...] = (
    (
        "lang-uk/recruitment-dataset-job-descriptions-english",
        "data/train-00000-of-00001.parquet",
        "job_descriptions_en.parquet",
    ),
    (
        "lang-uk/recruitment-dataset-candidate-profiles-english",
        "data/train-00000-of-00001.parquet",
        "candidate_profiles_en.parquet",
    ),
)


def download(repo_id: str, filename: str, local_name: str) -> Path:
    """Fetch one file from the Hub into :data:`DEST_DIR`."""
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    target = DEST_DIR / local_name
    if target.exists():
        print(f"  already present: {target.relative_to(PROJECT_ROOT)}")
        return target

    print(f"  downloading {repo_id}/{filename} ...")
    cached = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
    # copyfile streams; read_bytes() would hold a ~425 MB file in memory.
    shutil.copyfile(cached, target)
    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"  wrote {target.relative_to(PROJECT_ROOT)} ({size_mb:,.1f} MB)")
    return target


def main() -> int:
    """Download the requested corpora. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", action="store_true", help="Job descriptions only.")
    parser.add_argument("--cvs", action="store_true", help="Candidate profiles only.")
    args = parser.parse_args()

    selected = CORPORA
    if args.jobs:
        selected = (CORPORA[0],)
    elif args.cvs:
        selected = (CORPORA[1],)

    print("Djinni Recruitment Dataset (MIT, lang-uk / Djinni platform)")
    print(f"destination: {DEST_DIR.relative_to(PROJECT_ROOT)}  [gitignored]")
    print()

    for repo_id, filename, local_name in selected:
        try:
            download(repo_id, filename, local_name)
        except Exception as exc:
            print(f"  FAILED {repo_id}: {exc}", file=sys.stderr)
            return 1

    print()
    print("Next: python scripts/pii_scan_djinni.py")
    print("The CV corpus is advertised as anonymised but its method is not")
    print("documented. Verify that empirically before using it.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
