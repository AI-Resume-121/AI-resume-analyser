"""Converts the span-labelled corpus into BIO token-classification examples.

    python -m training.bio_dataset --split train --report

Every gold skill carries an ``evidence_span`` with exact character offsets,
which is what makes this conversion possible at all: the tokeniser's offset
mapping is aligned against those spans to produce per-token ``B-SKILL`` /
``I-SKILL`` / ``O`` labels. A corpus labelled only with skill *names* could not
be converted without re-finding each name, which is the ambiguity the spans
were introduced to remove.

Documents are chunked to a word-piece budget with overlap, because a resume is
far longer than the model's window. Chunking has two consequences worth
stating:

* **Training sees overlapped regions twice.** Tokens in an overlap appear in
  two chunks, so they are mildly oversampled. The alternative - dropping the
  overlap - loses every entity that straddles a boundary, which is worse.
* **Inference must reconcile overlaps.** Two chunks can disagree about the same
  token. :func:`merge_chunk_predictions` resolves that by preferring the chunk
  where the token sits further from an edge, since a token near a boundary has
  less context.

Labels are at the token level; the eval metric remains span-level F1 over the
canonical matching rule, so decoding is a separate concern from training.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.evidence import find_evidence  # noqa: E402
from data.gen.instruct_schema import InstructExample, read_jsonl  # noqa: E402

SPLIT_DIR: Final[Path] = PROJECT_ROOT / "data" / "instruct" / "splits"

#: BIO scheme over a single entity type. A richer scheme (one type per skill
#: category) would split the already-small positive class further.
LABELS: Final[tuple[str, ...]] = ("O", "B-SKILL", "I-SKILL")
LABEL_TO_ID: Final[dict[str, int]] = {label: i for i, label in enumerate(LABELS)}

#: Word-piece budget per chunk, excluding the two special tokens.
MAX_TOKENS: Final[int] = 200

#: Overlap between consecutive chunks, so an entity on a boundary survives in
#: at least one chunk whole.
OVERLAP_TOKENS: Final[int] = 40

#: Label id ignored by the loss, for special tokens and padding.
IGNORE_INDEX: Final[int] = -100


@dataclass(slots=True)
class BioChunk:
    """One training chunk: token ids, labels, and provenance for debugging."""

    example_id: str
    chunk_index: int
    input_ids: list[int]
    attention_mask: list[int]
    labels: list[int]
    #: Character offsets per token, for decoding predictions back to spans.
    offsets: list[tuple[int, int]]
    #: Token index of the first token not in the previous chunk's overlap.
    first_new_token: int = 0

    @property
    def entity_tokens(self) -> int:
        """Tokens labelled as part of a skill."""
        return sum(1 for label in self.labels if label > 0)


@dataclass
class ConversionStats:
    """What the conversion produced and what it had to drop."""

    documents: int = 0
    chunks: int = 0
    gold_spans: int = 0
    aligned_spans: int = 0
    #: Spans shrunk from a clause to the mention inside it.
    narrowed: int = 0
    #: Spans where the skill name was not findable in its own evidence span.
    not_narrowable: list[str] = field(default_factory=list)
    #: Spans whose character range matched no token boundary at all.
    unalignable: list[str] = field(default_factory=list)
    #: Spans dropped because they overlapped an already-labelled span.
    overlapping: list[str] = field(default_factory=list)
    label_counts: Counter[str] = field(default_factory=Counter)

    @property
    def alignment_rate(self) -> float:
        """Return the share of gold spans aligned to tokens."""
        return self.aligned_spans / max(self.gold_spans, 1)

    @property
    def entity_token_share(self) -> float:
        """Return the share of tokens labelled as skill entities."""
        total = sum(self.label_counts.values())
        positive = self.label_counts["B-SKILL"] + self.label_counts["I-SKILL"]
        return positive / max(total, 1)


def mention_candidates(name: str, canonical_id: str, surfaces) -> list[str]:
    """Surfaces to look for, longest first.

    The gold ``name`` is a canonical form, so it is often not the string in the
    document: a label of ``Node.js`` over text reading ``Node``, ``CI/CD`` over
    ``CI pipelines``, ``Bash scripting`` over ``shell automation``. Seven of the
    eight spans that resisted narrowing were this mismatch, not bad data, so
    the alias surfaces for the skill are tried as well.
    """
    candidates = {name}
    if surfaces is not None:
        candidates.update(surfaces.get(canonical_id, ()))
    return sorted(candidates, key=len, reverse=True)


def narrow_to_mention(
    document: str, start: int, end: int, name: str,
    *, canonical_id: str = "", surfaces=None,
) -> tuple[int, int]:
    """Shrink a clause-level evidence span to the skill mention inside it.

    The corpus's evidence spans were built to prove *grounding* - that a
    claimed skill is supported by the document - so 37.5% of them are a whole
    clause: the span for ``React.js`` is ``"Comfortable with React.js and
    Node, still learning to enjoy "``. That is correct evidence and the wrong
    granularity for token classification: labelling the clause would teach the
    model that the sentence is the entity, and it is why 627 spans in the train
    split share a start/end pair with another skill.

    The search is confined to the evidence span, so the span still resolves the
    ambiguity of which mention is meant when a skill occurs more than once. The
    matcher is the project's canonical rule, the same one the hallucination
    metric uses, so a narrowed span is one the extractor would also match.

    Returns the original span unchanged when the name cannot be found inside
    it, which keeps the caller's accounting honest rather than silently
    dropping a label.
    """
    window = document[start:end]
    for candidate in mention_candidates(name, canonical_id, surfaces):
        found = find_evidence(window, candidate)
        if found:
            local_start, local_end = found[0]
            return start + local_start, start + local_end
    return start, end


def _span_token_range(
    offsets: list[tuple[int, int]], start: int, end: int
) -> tuple[int, int] | None:
    """Token index range covering characters ``[start, end)``.

    A token counts as inside the span when it overlaps it at all, so a span
    that begins mid-token still labels that token rather than being dropped.
    """
    first = last = None
    for index, (token_start, token_end) in enumerate(offsets):
        if token_end <= token_start:  # special token
            continue
        if token_start < end and start < token_end:
            first = index if first is None else first
            last = index
    return (first, last) if first is not None else None


def label_document(
    document: str, spans: list[tuple[int, int]], tokenizer
) -> tuple[list[int], list[tuple[int, int]], list[str], list[str]]:
    """Tokenise ``document`` and produce BIO labels from character spans.

    Returns:
        ``(input_ids, offsets, labels, dropped)`` for the whole document,
        without chunking. ``dropped`` names spans that could not be aligned.
    """
    encoding = tokenizer(
        document, add_special_tokens=False, return_offsets_mapping=True,
        truncation=False,
    )
    offsets = [tuple(pair) for pair in encoding["offset_mapping"]]
    labels = ["O"] * len(offsets)
    dropped: list[str] = []

    # Longest spans first, so a nested span cannot claim tokens the enclosing
    # span needs and leave it half-labelled.
    for start, end in sorted(spans, key=lambda s: s[1] - s[0], reverse=True):
        found = _span_token_range(offsets, start, end)
        if found is None:
            dropped.append(f"{start}:{end}")
            continue
        first, last = found
        if any(labels[i] != "O" for i in range(first, last + 1)):
            dropped.append(f"{start}:{end}(overlap)")
            continue
        labels[first] = "B-SKILL"
        for index in range(first + 1, last + 1):
            labels[index] = "I-SKILL"

    return encoding["input_ids"], offsets, labels, dropped


def chunk_document(
    example_id: str,
    input_ids: list[int],
    offsets: list[tuple[int, int]],
    labels: list[str],
    tokenizer,
    *,
    max_tokens: int = MAX_TOKENS,
    overlap: int = OVERLAP_TOKENS,
) -> list[BioChunk]:
    """Split a labelled document into overlapping chunks with special tokens."""
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    chunks: list[BioChunk] = []
    stride = max_tokens - overlap
    position = 0
    index = 0

    while position < len(input_ids):
        window = slice(position, position + max_tokens)
        body_ids = input_ids[window]
        body_labels = [LABEL_TO_ID[label] for label in labels[window]]
        body_offsets = list(offsets[window])

        # A chunk must not open mid-entity: an I-SKILL first token would teach
        # the model a sequence BIO forbids, so it is promoted to B-SKILL.
        if body_labels and body_labels[0] == LABEL_TO_ID["I-SKILL"]:
            body_labels[0] = LABEL_TO_ID["B-SKILL"]

        chunks.append(
            BioChunk(
                example_id=example_id,
                chunk_index=index,
                input_ids=[cls_id, *body_ids, sep_id],
                attention_mask=[1] * (len(body_ids) + 2),
                labels=[IGNORE_INDEX, *body_labels, IGNORE_INDEX],
                offsets=[(0, 0), *body_offsets, (0, 0)],
                first_new_token=1 if position == 0 else 1 + overlap,
            )
        )
        if position + max_tokens >= len(input_ids):
            break
        position += stride
        index += 1

    return chunks


def build_surface_index() -> dict[str, list[str]]:
    """Map each canonical id to every surface form of that skill."""
    from app.skills.normalizer import load_alias_map
    from app.skills.taxonomy import load_taxonomy

    alias_map = load_alias_map()
    index: dict[str, list[str]] = {}
    for skill in load_taxonomy().skills:
        surfaces = set(skill.all_labels)
        surfaces.update(alias_map.display_forms_for(skill.preferred_label))
        index[skill.skill_id] = sorted(surfaces, key=len, reverse=True)
    return index


def convert_split(
    examples: list[InstructExample], tokenizer, surfaces=None, **chunk_kwargs
) -> tuple[list[BioChunk], ConversionStats]:
    """Convert a split into BIO chunks, reporting what was dropped."""
    stats = ConversionStats()
    out: list[BioChunk] = []

    for example in examples:
        spans: list[tuple[int, int]] = []
        for skill in example.output["skills"]:
            raw_start = skill["evidence_span"]["start"]
            raw_end = skill["evidence_span"]["end"]
            start, end = narrow_to_mention(
                example.input, raw_start, raw_end, skill["name"],
                canonical_id=skill.get("canonical_id", "") or "",
                surfaces=surfaces,
            )
            if (start, end) != (raw_start, raw_end):
                stats.narrowed += 1
            elif raw_end - raw_start > len(skill["name"]) + 2:
                stats.not_narrowable.append(f"{example.id}:{skill['name']}")
            spans.append((start, end))
        stats.documents += 1
        stats.gold_spans += len(spans)

        input_ids, offsets, labels, dropped = label_document(
            example.input, spans, tokenizer
        )
        stats.aligned_spans += len(spans) - len(dropped)
        for item in dropped:
            (stats.overlapping if item.endswith("(overlap)") else stats.unalignable).append(
                f"{example.id}@{item}"
            )
        stats.label_counts.update(labels)

        chunks = chunk_document(
            example.id, input_ids, offsets, labels, tokenizer, **chunk_kwargs
        )
        stats.chunks += len(chunks)
        out.extend(chunks)

    return out, stats


def merge_chunk_predictions(
    chunks: list[BioChunk], predictions: list[list[int]]
) -> dict[str, dict[int, int]]:
    """Reconcile overlapping chunk predictions into one label per character.

    Two chunks can disagree about a token in their overlap. The chunk where the
    token sits further from an edge wins, because a token near a boundary has
    less context on one side.

    Returns:
        ``{example_id: {char_start: label_id}}``.
    """
    best: dict[str, dict[int, tuple[int, int]]] = {}
    for chunk, predicted in zip(chunks, predictions):
        for position, (offset, label) in enumerate(zip(chunk.offsets, predicted)):
            if offset == (0, 0):
                continue
            distance = min(position, len(predicted) - 1 - position)
            slot = best.setdefault(chunk.example_id, {})
            current = slot.get(offset[0])
            if current is None or distance > current[1]:
                slot[offset[0]] = (label, distance)
    return {
        example_id: {start: label for start, (label, _) in slots.items()}
        for example_id, slots in best.items()
    }


def main() -> int:
    """Convert a split and report the statistics. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="train", choices=["train", "val", "test"])
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--overlap", type=int, default=OVERLAP_TOKENS)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    path = SPLIT_DIR / f"{args.split}.jsonl"
    if not path.exists():
        print(f"{path} missing. Freeze the splits first.", file=sys.stderr)
        return 2

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    chunks, stats = convert_split(
        read_jsonl(path), tokenizer, surfaces=build_surface_index(),
        max_tokens=args.max_tokens, overlap=args.overlap,
    )

    print(f"split: {args.split}   tokenizer: {args.model}")
    print(f"  documents          : {stats.documents}")
    print(f"  chunks             : {stats.chunks} "
          f"({stats.chunks / max(stats.documents, 1):.1f} per document)")
    print(f"  gold spans         : {stats.gold_spans}")
    print(f"  narrowed to mention: {stats.narrowed} "
          f"({stats.narrowed / max(stats.gold_spans, 1):.1%})")
    print(f"  not narrowable     : {len(stats.not_narrowable)}")
    if stats.not_narrowable:
        print(f"    -> {stats.not_narrowable[:6]}")
    print(f"  aligned            : {stats.aligned_spans} ({stats.alignment_rate:.1%})")
    print(f"  unalignable        : {len(stats.unalignable)}")
    print(f"  dropped (overlap)  : {len(stats.overlapping)}")
    print(f"  label distribution : {dict(stats.label_counts)}")
    print(f"  entity token share : {stats.entity_token_share:.2%}")
    lengths = [sum(c.attention_mask) for c in chunks]
    if lengths:
        print(f"  chunk length       : min {min(lengths)} "
              f"median {sorted(lengths)[len(lengths) // 2]} max {max(lengths)}")
    for label, items in (("unalignable", stats.unalignable),
                         ("overlap-dropped", stats.overlapping)):
        if items:
            print(f"  first {label}: {items[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
