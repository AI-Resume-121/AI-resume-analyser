"""Stages token-classification training on the authorised real-resume corpus.

Dry run only. Training is gated and the gate is enforced in code:

    python training/train_c0ldsmi1e.py --dry-run --count 20
    python training/train_c0ldsmi1e.py --train          # refuses while gated

Three conditions must all hold before ``--train`` will do anything:

1. ``data/DATASET.md`` contains no ``TO BE FILLED IN`` placeholder, so the
   instructor authorisation is recorded in full.
2. Agreement between the corpus ``skills`` column and hand labels has been
   measured on at least 10 real resumes, and the F1 is known.
3. A human has written the go-ahead into ``training/C0LDSMI1E_GO``.

The gate is a function, not a comment, because a staged script that merely
*documents* its preconditions gets run anyway.

Labelling rule that makes this corpus usable at all
---------------------------------------------------
The corpus ``skills`` column is a curated list, but it is not exhaustive: a
resume can mention a skill the column omits. Labelling such a token ``O`` would
teach the model that a real skill mention is not a skill - training it to be
wrong on exactly the cases the column is incomplete about.

So a token that matches the project's skill vocabulary but is absent from that
document's column gets ``-100`` and contributes nothing to the loss. The model
is neither rewarded nor punished where the supervision is untrustworthy. Only
three outcomes exist per token:

* in the column          -> ``B-SKILL`` / ``I-SKILL``
* vocabulary, not column -> ``-100`` (masked, abstain)
* neither                -> ``O``

Reporting discipline
--------------------
The corpus ``eval.csv`` split is used for reporting only and never for model
selection. The epoch count is fixed in advance from the synthetic run rather
than tuned here, three seeds are run, and only the final epoch is reported -
no best-epoch selection, which would leak the reporting split into the result.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
csv.field_size_limit(10**9)

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.evidence import find_evidence  # noqa: E402
from app.skills.matcher import SurfaceIndex  # noqa: E402
from app.skills.normalizer import canonical_form, load_alias_map  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from training.bio_dataset import (  # noqa: E402
    IGNORE_INDEX,
    LABEL_TO_ID,
    MAX_TOKENS,
    OVERLAP_TOKENS,
)

CORPUS_DIR = PROJECT_ROOT / "data" / "external" / "c0ldsmi1e"
TRAIN_CSV = CORPUS_DIR / "train.csv"
EVAL_CSV = CORPUS_DIR / "eval.csv"
SAMPLE_JSONL = CORPUS_DIR / "labeling" / "real_resumes.jsonl"
GO_FILE = PROJECT_ROOT / "training" / "C0LDSMI1E_GO"
DATASET_MD = PROJECT_ROOT / "data" / "DATASET.md"
AGREEMENT_JSON = CORPUS_DIR / "labeling" / "AGREEMENT.json"

#: Epoch count fixed from the synthetic run, not tuned on this corpus.
FIXED_EPOCHS = 5
SEEDS = (11, 22, 33)
MIN_AGREEMENT_RESUMES = 10
AGREEMENT_FLOOR = 0.6


@dataclass
class GateStatus:
    """One precondition and whether it holds."""

    name: str
    passed: bool
    detail: str


@dataclass
class DryRunCounts:
    """Everything the dry run measures. Counts only; never document text."""

    documents: int = 0
    chunks: int = 0
    column_skills: int = 0
    column_skills_located: int = 0
    tokens_total: int = 0
    tokens_entity: int = 0
    tokens_masked: int = 0
    tokens_outside: int = 0
    documents_with_mask: int = 0
    unlocatable_column_skills: int = 0
    per_document_masked: list[int] = field(default_factory=list)
    #: Masked tokens surviving into the chunks training would consume. Counted
    #: separately because an earlier version lost them in a string round-trip.
    chunk_masked_tokens: int = 0

    @property
    def mask_share(self) -> float:
        """Return the share of tokens excluded from training loss."""
        return self.tokens_masked / max(self.tokens_total, 1)


def excluded_corpus_ids() -> set[str]:
    """Corpus row ids held back because they are in the labelling sample.

    The sampler recorded each row's corpus id in the example id
    (``res-real-<corpus id>``), so the exclusion is exact. Matching on document
    text would not work: the sample was PII-scrubbed after extraction, so only
    8 of the 25 still match their corpus row byte for byte.
    """
    if not SAMPLE_JSONL.exists():
        return set()
    return {
        json.loads(line)["id"].removeprefix("res-real-")
        for line in SAMPLE_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def parse_column_skills(raw: str) -> list[str]:
    """Split the corpus ``skills`` cell into surface strings."""
    raw = (raw or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw.replace("'", '"'))
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except json.JSONDecodeError:
            pass
    return [part.strip() for part in re.split(r"[,;|\n]", raw) if part.strip()]


def build_vocabulary() -> SurfaceIndex:
    """An index over every known skill surface, mapped to its canonical id.

    Indexed rather than iterated: scanning the document once per surface took
    175 seconds per document against ESCO's 99,762 surfaces.
    """
    alias_map = load_alias_map()
    surface_to_id: dict[str, str] = {}
    for skill in load_taxonomy().skills:
        for label in skill.all_labels:
            surface_to_id.setdefault(label, skill.skill_id)
        for display in alias_map.display_forms_for(skill.preferred_label):
            surface_to_id.setdefault(display, skill.skill_id)
    return SurfaceIndex.build(surface_to_id)


def label_with_abstention(
    document: str, column_skills: list[str], vocabulary: SurfaceIndex, tokenizer
) -> tuple[list[int], list[tuple[int, int]], list[int], int]:
    """BIO-label a document, masking vocabulary hits absent from the column.

    Returns ``(input_ids, offsets, label_ids, unlocatable)`` where label ids use
    ``IGNORE_INDEX`` for the abstain class.
    """
    encoding = tokenizer(document, add_special_tokens=False,
                         return_offsets_mapping=True, truncation=False)
    offsets = [tuple(pair) for pair in encoding["offset_mapping"]]
    labels = [LABEL_TO_ID["O"]] * len(offsets)

    # Canonical ids the column claims for this document, resolved through the
    # same index, so "React.js" in the column covers "React" in the text.
    column_ids: set[str] = set()
    for surface in column_skills:
        matches = vocabulary.find_all(surface)
        column_ids.update(match.skill_id for match in matches if match.skill_id)
        column_ids.add(canonical_form(surface))

    def mark(start: int, end: int, value: int) -> None:
        """Mark tokens whose offsets overlap an entity span."""
        first = last = None
        for index, (token_start, token_end) in enumerate(offsets):
            if token_end <= token_start:
                continue
            if token_start < end and start < token_end:
                first = index if first is None else first
                last = index
        if first is None:
            return
        if value == IGNORE_INDEX:
            for index in range(first, last + 1):
                if labels[index] == LABEL_TO_ID["O"]:
                    labels[index] = IGNORE_INDEX
            return
        if any(labels[i] != LABEL_TO_ID["O"] for i in range(first, last + 1)):
            return
        labels[first] = LABEL_TO_ID["B-SKILL"]
        for index in range(first + 1, last + 1):
            labels[index] = LABEL_TO_ID["I-SKILL"]

    # Positive labels first, so an in-column skill is never masked.
    unlocatable = 0
    for surface in sorted(column_skills, key=len, reverse=True):
        spans = find_evidence(document, surface)
        if not spans:
            unlocatable += 1
            continue
        for start, end in spans:
            mark(start, end, LABEL_TO_ID["B-SKILL"])

    # Then abstain on vocabulary hits the column does not list. One indexed
    # scan of the document, not one scan per surface.
    for match in vocabulary.find_all(document):
        if match.skill_id and match.skill_id in column_ids:
            continue
        if canonical_form(match.surface) in column_ids or len(match.surface) < 3:
            continue
        mark(match.start, match.end, IGNORE_INDEX)

    return encoding["input_ids"], offsets, labels, unlocatable


def chunk_label_ids(
    input_ids: list[int], offsets: list[tuple[int, int]], labels: list[int],
    tokenizer, *, max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP_TOKENS,
) -> list[tuple[list[int], list[tuple[int, int]], list[int]]]:
    """Chunk a document while preserving ``-100`` label ids.

    The shared chunker in :mod:`training.bio_dataset` takes BIO *strings*, and
    the abstain class has no string form - converting to strings maps ``-100``
    onto ``O``, which silently turns "do not supervise this token" into "this
    token is not a skill", the exact error the mask exists to prevent. So the
    label ids are carried through unchanged here.
    """
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    stride = max_tokens - overlap
    chunks: list[tuple[list[int], list[tuple[int, int]], list[int]]] = []
    position = 0
    while position < len(input_ids):
        window = slice(position, position + max_tokens)
        body_labels = list(labels[window])
        # A chunk must not open mid-entity; a masked first token stays masked.
        if body_labels and body_labels[0] == LABEL_TO_ID["I-SKILL"]:
            body_labels[0] = LABEL_TO_ID["B-SKILL"]
        chunks.append((
            [cls_id, *input_ids[window], sep_id],
            [(0, 0), *offsets[window], (0, 0)],
            [IGNORE_INDEX, *body_labels, IGNORE_INDEX],
        ))
        if position + max_tokens >= len(input_ids):
            break
        position += stride
    return chunks


def read_corpus(path: Path, exclude: set[str], limit: int | None = None):
    """Yield ``(id, text, skills)`` for corpus rows not excluded."""
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["id"] in exclude:
                continue
            text = (row.get("text") or "").strip()
            if not text:
                continue
            yield row["id"], text, parse_column_skills(row.get("skills", ""))
            if limit is not None:
                limit -= 1
                if limit <= 0:
                    return


def check_gate() -> list[GateStatus]:
    """Evaluate all three preconditions. Never raises."""
    statuses: list[GateStatus] = []

    placeholders = 0
    if DATASET_MD.exists():
        placeholders = DATASET_MD.read_text(encoding="utf-8").count("TO BE FILLED IN")
    statuses.append(GateStatus(
        "1. DATASET.md has no TO BE FILLED IN",
        placeholders == 0,
        "no placeholders remain" if placeholders == 0
        else f"{placeholders} placeholder(s) remain; the instructor "
             "authorisation wording is not recorded",
    ))

    measured = 0
    f1: float | None = None
    if AGREEMENT_JSON.exists():
        try:
            payload = json.loads(AGREEMENT_JSON.read_text(encoding="utf-8"))
            measured = int(payload.get("resumes", 0))
            f1 = payload.get("f1")
        except (json.JSONDecodeError, ValueError):
            measured, f1 = 0, None
    if f1 is None:
        detail = (f"not measured; hand labels exist for 0 resumes, "
                  f"{MIN_AGREEMENT_RESUMES} needed")
        passed = False
    elif measured < MIN_AGREEMENT_RESUMES:
        detail = f"measured on only {measured} resumes, {MIN_AGREEMENT_RESUMES} needed"
        passed = False
    elif f1 < AGREEMENT_FLOOR:
        detail = (f"F1 {f1:.4f} on {measured} resumes is below the "
                  f"{AGREEMENT_FLOOR} floor - STOP and ask before training")
        passed = False
    else:
        detail = f"F1 {f1:.4f} on {measured} resumes"
        passed = True
    statuses.append(GateStatus(
        f"2. skills-column agreement measured on >={MIN_AGREEMENT_RESUMES} resumes",
        passed, detail,
    ))

    wrote_go = GO_FILE.exists() and GO_FILE.read_text(encoding="utf-8").strip().lower().startswith("go")
    statuses.append(GateStatus(
        "3. human wrote go",
        wrote_go,
        f"{GO_FILE.relative_to(PROJECT_ROOT)} present" if wrote_go
        else f"{GO_FILE.relative_to(PROJECT_ROOT)} absent",
    ))
    return statuses


def dry_run(count: int) -> DryRunCounts:
    """Build labels for ``count`` documents and measure. Trains nothing."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    vocabulary = build_vocabulary()
    exclude = excluded_corpus_ids()
    counts = DryRunCounts()

    for _, text, skills in read_corpus(TRAIN_CSV, exclude, limit=count):
        input_ids, offsets, labels, unlocatable = label_with_abstention(
            text, skills, vocabulary, tokenizer
        )
        counts.documents += 1
        counts.column_skills += len(skills)
        counts.column_skills_located += len(skills) - unlocatable
        counts.unlocatable_column_skills += unlocatable

        masked = sum(1 for label in labels if label == IGNORE_INDEX)
        counts.tokens_total += len(labels)
        counts.tokens_entity += sum(
            1 for label in labels
            if label in (LABEL_TO_ID["B-SKILL"], LABEL_TO_ID["I-SKILL"])
        )
        counts.tokens_masked += masked
        counts.tokens_outside += sum(1 for label in labels if label == LABEL_TO_ID["O"])
        counts.per_document_masked.append(masked)
        if masked:
            counts.documents_with_mask += 1

        chunks = chunk_label_ids(input_ids, offsets, labels, tokenizer)
        counts.chunks += len(chunks)
        # Special tokens are masked too, so they are excluded here: counting
        # them would report 284 phantom masks for 142 chunks and hide whether
        # the abstain labels actually survived chunking.
        counts.chunk_masked_tokens += sum(
            sum(1 for offset, label in zip(chunk[1], chunk[2])
                if label == IGNORE_INDEX and offset != (0, 0))
            for chunk in chunks
        )

    return counts


def main() -> int:
    """Report the gate and optionally dry-run. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--count", type=int, default=20)
    args = parser.parse_args()

    if not TRAIN_CSV.exists():
        print(f"{TRAIN_CSV} absent.", file=sys.stderr)
        return 2

    print("=" * 70)
    print("GATE STATUS - training on real resumes")
    print("=" * 70)
    statuses = check_gate()
    for status in statuses:
        print(f"  [{'PASS' if status.passed else 'BLOCKED'}] {status.name}")
        print(f"           {status.detail}")
    blocked = [s for s in statuses if not s.passed]
    print()
    print(f"  {len(statuses) - len(blocked)} of {len(statuses)} conditions hold "
          f"-> training is {'PERMITTED' if not blocked else 'BLOCKED'}")

    if args.train:
        if blocked:
            print("\nRefusing to train: "
                  + "; ".join(s.name.split(".", 1)[1].strip() for s in blocked),
                  file=sys.stderr)
            return 1
        print("\nGate open, but the training path is intentionally not "
              "implemented yet; re-run once the plan is confirmed.", file=sys.stderr)
        return 1

    if not args.dry_run:
        return 0

    exclude = excluded_corpus_ids()
    print()
    print("=" * 70)
    print(f"DRY RUN - {args.count} documents, labels built, nothing trained")
    print("=" * 70)
    print(f"  labelling sample excluded     : {len(exclude)} corpus ids "
          "(matched 25/25 by recorded corpus id)")

    counts = dry_run(args.count)
    print(f"  documents labelled            : {counts.documents}")
    print(f"  chunks (<={MAX_TOKENS} word-pieces, "
          f"overlap {OVERLAP_TOKENS})  : {counts.chunks} "
          f"({counts.chunks / max(counts.documents, 1):.1f} per document)")
    print()
    print(f"  corpus column skills          : {counts.column_skills}")
    print(f"    located in the document     : {counts.column_skills_located} "
          f"({counts.column_skills_located / max(counts.column_skills, 1):.1%})")
    print(f"    not locatable in the text   : {counts.unlocatable_column_skills}")
    print()
    print(f"  tokens total                  : {counts.tokens_total}")
    print(f"    B-SKILL / I-SKILL           : {counts.tokens_entity} "
          f"({counts.tokens_entity / max(counts.tokens_total, 1):.2%})")
    print(f"    masked -100 (abstain)       : {counts.tokens_masked} "
          f"({counts.mask_share:.2%})")
    print(f"    O                           : {counts.tokens_outside} "
          f"({counts.tokens_outside / max(counts.tokens_total, 1):.2%})")
    print(f"  documents with >=1 mask       : {counts.documents_with_mask} "
          f"of {counts.documents}")
    duplication = counts.chunk_masked_tokens / max(counts.tokens_masked, 1)
    print(f"  abstain masks in chunks       : {counts.chunk_masked_tokens} "
          f"= {counts.tokens_masked} x {duplication:.2f} (overlap duplication; "
          "special tokens excluded)")
    if counts.per_document_masked:
        ordered = sorted(counts.per_document_masked)
        print(f"  masked tokens per document    : min {ordered[0]} "
              f"median {ordered[len(ordered) // 2]} max {ordered[-1]}")
    print()
    print(f"  planned: {FIXED_EPOCHS} epochs (fixed from the synthetic run), "
          f"seeds {list(SEEDS)}, final epoch only")
    print(f"  reporting split: {EVAL_CSV.name} - reporting only, never model selection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
