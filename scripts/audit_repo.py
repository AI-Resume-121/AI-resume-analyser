"""Scans what git would commit (or has committed) for secrets and personal data.

    # Before a commit: everything git would add (tracked + untracked, not ignored)
    python scripts/audit_repo.py --mode worktree --names-file ../resume_name_mapping__PRIVATE.csv --private-dir data/private

    # Before going public: every added line in every commit on every branch
    python scripts/audit_repo.py --mode history --names-file ../resume_name_mapping__PRIVATE.csv

Checks: forbidden paths, secret-shaped strings, email addresses, phone numbers,
identity terms (real names), and verbatim overlap with the private resumes.

Real names are never stored in this script. They are read at runtime from the
name-mapping file kept OUTSIDE the repository, and every identity hit is
reported redacted, as ``[identity term #k]``. Secret hits are reported as
path:line only. Nothing this script prints can itself leak what it found.

Emails at reserved domains (RFC 2606/6761: example.com, .invalid, ...) and the
generator's undialable ``+91 0xxxx`` numbers are classified as synthetic; they
are still listed, so the classification can be checked rather than trusted.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import hashlib
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.parsing.normalizer import normalize_text  # noqa: E402
from app.parsing.pii_scrubber import _EMAIL_RE, _PHONE_RE  # noqa: E402

FORBIDDEN_PATH_RE = re.compile(
    r"(^|/)\.env(\.(?!example$)[^/]*)?$"
    r"|^data/(private|external|taxonomy/esco)/"
    r"|\.(gguf|safetensors|bin|pt|pth|ckpt|onnx|pdf|docx|doc)$",
    re.IGNORECASE,
)

SECRET_RE = re.compile(
    r"sk-[A-Za-z0-9_-]{20,}"
    r"|hf_[A-Za-z0-9]{30,}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|Bearer\s+[A-Za-z0-9._~+/=-]{20,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|(AICREDITS_API_KEY|DEEPSEEK_API_KEY|HF_TOKEN)\s*=\s*(?!sk-replace-me)[^\s#]{8,}"
)

SYNTHETIC_EMAIL_RE = re.compile(
    r"@(example\.(com|org|net)|[\w.-]+\.(invalid|example|test))$|^noreply@", re.IGNORECASE
)
SYNTHETIC_PHONE_RE = re.compile(r"^\+91[\s.-]?0")

#: Filename fragments that are not names.
_NAME_STOPWORDS = frozenset(
    {"resume", "cv", "main", "my", "candidate", "final", "updated", "new", "pdf",
     "docx", "developer", "engineer", "software", "react", "native", "test",
     "softwaretestengineer", "the", "and"}
)

SHINGLE_WORDS = 8
MAX_SCAN_BYTES = 5 * 1024 * 1024

#: Paths held to zero tolerance for contact details. These are generated or
#: real-world *data*: any reachable email or phone in them is a leak.
#:
#: Everywhere else - detector sources, their tests, documentation - a
#: non-placeholder number is usually a deliberate negative fixture proving the
#: detector fires. Without this split the audit reports its own test suite as a
#: finding on every run, and a real leak would be lost in that noise.
STRICT_PREFIXES = ("data/instruct/", "data/external/", "data/gen/cache/")


@dataclass(frozen=True)
class Hit:
    category: str
    path: str
    line: int
    detail: str

    @property
    def is_strict(self) -> bool:
        """True when this hit is in a data corpus, where it is a real leak."""
        return self.path.replace("\\", "/").startswith(STRICT_PREFIXES)


def _git(*args: str) -> str:
    """Run a Git command and return its captured output."""
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True, encoding="utf-8",
        errors="replace",
    ).stdout


def identity_terms(names_file: Path | None) -> list[str]:
    """Name tokens from the external mapping file plus the local OS username."""
    terms: set[str] = set()
    sources: list[str] = [getpass.getuser()]
    if names_file and names_file.exists():
        with names_file.open(encoding="utf-8-sig", newline="") as handle:
            sources += [row["original_name"] for row in csv.DictReader(handle)]
    for source in sources:
        stem = re.sub(r"\.\w+$", "", source)
        for token in re.split(r"[^A-Za-z]+", stem):
            if len(token) >= 3 and token.lower() not in _NAME_STOPWORDS:
                terms.add(token.lower())
    return sorted(terms)


def private_shingles(private_dir: Path | None) -> set[str]:
    """Hashed 8-word shingles of every private resume. Text is never kept."""
    if not private_dir or not private_dir.exists():
        return set()
    from app.parsing.dispatch import extract_document

    hashes: set[str] = set()
    for path in sorted(private_dir.iterdir()):
        try:
            words = normalize_text(extract_document(path).text).lower().split()
        except Exception:
            continue
        for i in range(len(words) - SHINGLE_WORDS + 1):
            shingle = " ".join(words[i : i + SHINGLE_WORDS])
            hashes.add(hashlib.sha256(shingle.encode()).hexdigest())
    return hashes


def scan_line(path: str, number: int, text: str, terms: list[str]) -> list[Hit]:
    """All findings on one line."""
    hits: list[Hit] = []
    if SECRET_RE.search(text):
        hits.append(Hit("secret", path, number, "secret-shaped string (not shown)"))
    for match in _EMAIL_RE.finditer(text):
        kind = "synthetic" if SYNTHETIC_EMAIL_RE.search(match.group()) else "REAL?"
        hits.append(Hit(f"email:{kind}", path, number, match.group()))
    for match in _PHONE_RE.finditer(text):
        kind = "synthetic" if SYNTHETIC_PHONE_RE.search(match.group()) else "REAL?"
        hits.append(Hit(f"phone:{kind}", path, number, match.group()))
    lowered = text.lower()
    for index, term in enumerate(terms, start=1):
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            hits.append(Hit("identity", path, number, f"[identity term #{index}]"))
    return hits


def worktree_lines() -> tuple[list[str], dict[str, list[str]]]:
    """Paths git would commit, and their text lines (binary files skipped)."""
    raw = _git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    paths = sorted(p for p in raw.split("\0") if p)
    contents: dict[str, list[str]] = {}
    for path in paths:
        file = Path(path)
        if not file.is_file() or file.stat().st_size > MAX_SCAN_BYTES:
            continue
        try:
            contents[path] = file.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
    return paths, contents


def history_lines() -> tuple[list[str], dict[str, list[str]]]:
    """Every path ever committed, and every added line, across all refs."""
    paths = sorted({p for p in _git("log", "--all", "--name-only", "--pretty=format:").splitlines() if p})
    contents: dict[str, list[str]] = defaultdict(list)
    current = "?"
    for line in _git("log", "--all", "-p", "--no-color", "--pretty=format:commit %H").splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif line.startswith("+") and not line.startswith("+++"):
            contents[current].append(line[1:])
    return paths, dict(contents)


def main() -> int:
    """Run the audit repo command-line workflow."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["worktree", "history"], default="worktree")
    parser.add_argument("--names-file", type=Path, help="Name mapping CSV kept OUTSIDE the repo.")
    parser.add_argument("--private-dir", type=Path, help="Private resumes, for verbatim-overlap check.")
    parser.add_argument("--out", type=Path, help="Write the full hit list here (keep it outside the repo).")
    args = parser.parse_args()

    paths, contents = worktree_lines() if args.mode == "worktree" else history_lines()
    terms = identity_terms(args.names_file)
    shingles = private_shingles(args.private_dir)

    hits: list[Hit] = [
        Hit("forbidden-path", path, 0, "path matches a never-commit rule")
        for path in paths
        if FORBIDDEN_PATH_RE.search(path.replace("\\", "/"))
    ]
    overlap: dict[str, int] = {}
    for path, lines in contents.items():
        for number, text in enumerate(lines, start=1):
            hits += scan_line(path, number, text, terms)
        if shingles:
            words = normalize_text("\n".join(lines)).lower().split()
            shared = sum(
                1
                for i in range(len(words) - SHINGLE_WORDS + 1)
                if hashlib.sha256(" ".join(words[i : i + SHINGLE_WORDS]).encode()).hexdigest() in shingles
            )
            if shared:
                overlap[path] = shared

    print(f"mode: {args.mode}")
    print(f"paths considered: {len(paths)}   text files scanned: {len(contents)}")
    print(f"identity terms loaded: {len(terms)}   private shingles: {len(shingles)}")
    print()

    # Always-serious categories, plus anything at all inside a data corpus.
    def serious(hit: Hit) -> bool:
        """Classify findings that require a nonzero audit result."""
        return (
            hit.category in {"secret", "forbidden-path", "identity"}
            or (hit.is_strict and "REAL?" in hit.category)
        )

    for label, selected in (
        ("FINDINGS (data corpora and always-serious categories)",
         [h for h in hits if serious(h)]),
        ("informational (detector sources, tests, docs - expected fixtures)",
         [h for h in hits if not serious(h)]),
    ):
        print(f"{label}:")
        by_category: dict[str, list[Hit]] = defaultdict(list)
        for hit in selected:
            by_category[hit.category].append(hit)
        if not by_category:
            print("    none")
        for category in sorted(by_category):
            group = by_category[category]
            files = defaultdict(list)
            for hit in group:
                files[hit.path].append(hit.line)
            print(f"    {category}: {len(group)} hit(s) in {len(files)} file(s)")
            for path, lines in sorted(files.items()):
                shown = ", ".join(str(n) for n in lines[:8]) + (" ..." if len(lines) > 8 else "")
                print(f"        {path}  lines {shown}")
        print()

    print()
    print("verbatim overlap with private resumes (8-word shingles):",
          "none" if not overlap else "")
    for path, count in sorted(overlap.items()):
        print(f"    {path}: {count} shared shingle(s)")

    if args.out:
        with args.out.open("w", encoding="utf-8") as handle:
            for hit in hits:
                detail = hit.detail if not hit.category.startswith(("secret", "identity")) else hit.category
                handle.write(f"{hit.category}\t{hit.path}:{hit.line}\t{detail}\n")
        print(f"\nfull list: {args.out}")

    failures = [
        h for h in hits
        if h.category in {"secret", "forbidden-path", "identity"}
        or (h.is_strict and "REAL?" in h.category)
    ]
    return 1 if failures or overlap else 0


if __name__ == "__main__":
    raise SystemExit(main())
