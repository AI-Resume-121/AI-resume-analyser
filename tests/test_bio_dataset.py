"""Tests for the BIO token-classification conversion.

The properties here are the ones that silently corrupt a token classifier if
broken: spans must shrink to the actual mention, the BIO sequence must be
well-formed at every chunk boundary, and special tokens must not contribute to
the loss.
"""

from __future__ import annotations

import pytest

from training.bio_dataset import (
    IGNORE_INDEX,
    LABEL_TO_ID,
    MAX_TOKENS,
    BioChunk,
    chunk_document,
    convert_split,
    label_document,
    merge_chunk_predictions,
    narrow_to_mention,
)


@pytest.fixture(scope="module")
def tokenizer():
    """Provide tokenizer for this test."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained("distilbert-base-uncased")


# --- Narrowing clause spans to mentions -------------------------------------


def test_clause_span_narrows_to_the_mention() -> None:
    """37.4% of train spans are a clause, not a mention.

    Labelling the clause would teach the model that the sentence is the entity.
    """
    document = "Comfortable with React.js and Node, still learning to enjoy CSS."
    start, end = narrow_to_mention(document, 0, 60, "React.js")
    assert document[start:end] == "React.js"


def test_narrowing_searches_only_inside_the_evidence_span() -> None:
    """The span resolves which mention is meant when a skill repeats."""
    document = "Used Python early on. Later, Python became the main language."
    first = narrow_to_mention(document, 0, 21, "Python")
    second = narrow_to_mention(document, 22, len(document), "Python")
    assert document[first[0]:first[1]] == "Python"
    assert document[second[0]:second[1]] == "Python"
    assert first[0] < 21 <= second[0]


def test_narrowing_is_alias_aware() -> None:
    """Gold names are canonical; documents use surfaces.

    A label of ``Node.js`` over text reading ``Node`` accounted for most spans
    that resisted narrowing.
    """
    document = "Led the customer portal rebuild on React and Node."
    surfaces = {"seed:nodejs": ["Node.js", "Node", "NodeJS"]}
    start, end = narrow_to_mention(
        document, 0, len(document), "Node.js",
        canonical_id="seed:nodejs", surfaces=surfaces,
    )
    assert document[start:end] == "Node"


def test_unfindable_name_leaves_the_span_unchanged() -> None:
    """Returning the original span keeps the caller's accounting honest."""
    document = "Wrote TSQL queries to seed and verify test data."
    assert narrow_to_mention(document, 0, len(document), "Playwright") == (
        0, len(document)
    )


# --- BIO well-formedness ----------------------------------------------------


def test_labels_follow_bio_scheme(tokenizer) -> None:
    """Verify labels follow bio scheme."""
    document = "Built services with Java and Kubernetes daily."
    spans = [(20, 24), (29, 39)]
    _, offsets, labels, dropped = label_document(document, spans, tokenizer)
    assert dropped == []
    for index, label in enumerate(labels):
        if label == "I-SKILL":
            assert labels[index - 1] in {"B-SKILL", "I-SKILL"}
    assert labels.count("B-SKILL") == 2


def test_labelled_tokens_cover_the_span_text(tokenizer) -> None:
    """Verify labelled tokens cover the span text."""
    document = "Experience with scikit-learn and PostgreSQL."
    spans = [(16, 28), (33, 43)]
    _, offsets, labels, _ = label_document(document, spans, tokenizer)
    covered = "".join(
        document[offsets[i][0]:offsets[i][1]]
        for i, label in enumerate(labels) if label != "O"
    )
    assert "scikit" in covered and "postgresql" in covered.lower()


def test_nested_spans_do_not_half_label_the_longer_one(tokenizer) -> None:
    """Longest first, so an inner span cannot claim the outer one's tokens."""
    document = "Strong machine learning background."
    _, _, labels, dropped = label_document(
        document, [(7, 23), (15, 23)], tokenizer
    )
    assert labels.count("B-SKILL") == 1
    assert len(dropped) == 1 and dropped[0].endswith("(overlap)")


# --- Chunking ---------------------------------------------------------------


def test_chunks_respect_the_token_budget(tokenizer) -> None:
    """Verify chunks respect the token budget."""
    document = "Python Java Rust Go Kubernetes Docker. " * 40
    input_ids, offsets, labels, _ = label_document(document, [], tokenizer)
    chunks = chunk_document("x", input_ids, offsets, labels, tokenizer,
                            max_tokens=200, overlap=40)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.input_ids) <= 202  # budget plus [CLS] and [SEP]
        assert len(chunk.input_ids) == len(chunk.labels) == len(chunk.offsets)


def test_special_tokens_are_excluded_from_the_loss(tokenizer) -> None:
    """Verify special tokens are excluded from the loss."""
    document = "Used Java and Docker."
    input_ids, offsets, labels, _ = label_document(document, [(5, 9)], tokenizer)
    chunk = chunk_document("x", input_ids, offsets, labels, tokenizer)[0]
    assert chunk.labels[0] == IGNORE_INDEX
    assert chunk.labels[-1] == IGNORE_INDEX
    assert chunk.offsets[0] == (0, 0) and chunk.offsets[-1] == (0, 0)


def test_chunk_never_opens_mid_entity(tokenizer) -> None:
    """An I-SKILL first token is a sequence BIO forbids, so it is promoted."""
    labels = ["O"] * 50 + ["B-SKILL"] + ["I-SKILL"] * 5 + ["O"] * 50
    input_ids = list(range(len(labels)))
    offsets = [(i, i + 1) for i in range(len(labels))]
    chunks = chunk_document("x", input_ids, offsets, labels, tokenizer,
                            max_tokens=52, overlap=0)
    for chunk in chunks:
        body = [label for label in chunk.labels if label != IGNORE_INDEX]
        assert body[0] != LABEL_TO_ID["I-SKILL"]


def test_overlap_keeps_boundary_entities(tokenizer) -> None:
    """Dropping the overlap would lose every entity on a boundary."""
    labels = ["O"] * 198 + ["B-SKILL", "I-SKILL"] + ["O"] * 50
    input_ids = list(range(len(labels)))
    offsets = [(i, i + 1) for i in range(len(labels))]
    chunks = chunk_document("x", input_ids, offsets, labels, tokenizer,
                            max_tokens=MAX_TOKENS, overlap=40)
    whole = [
        c for c in chunks
        if c.labels.count(LABEL_TO_ID["B-SKILL"])
        and c.labels.count(LABEL_TO_ID["I-SKILL"])
    ]
    assert whole, "no chunk contains the boundary entity whole"


# --- Overlap reconciliation -------------------------------------------------


def test_merge_prefers_the_chunk_with_more_context() -> None:
    """A token near a chunk edge has less context, so the central one wins."""
    edge = BioChunk("d", 0, [0, 1, 2], [1, 1, 1], [IGNORE_INDEX, 1, IGNORE_INDEX],
                    [(0, 0), (10, 15), (0, 0)])
    central = BioChunk("d", 1, [0, 1, 2, 3, 4], [1] * 5,
                       [IGNORE_INDEX, 0, 0, 0, IGNORE_INDEX],
                       [(0, 0), (5, 9), (10, 15), (16, 20), (0, 0)])
    merged = merge_chunk_predictions([edge, central], [[0, 1, 0], [0, 0, 0, 0, 0]])
    assert merged["d"][10] == 0, "the more central chunk should win"


# --- End to end over the frozen splits --------------------------------------


def test_test_split_converts_without_losing_spans(tokenizer) -> None:
    """The held-out split must survive conversion nearly intact."""
    from app.core.config import PROJECT_ROOT
    from data.gen.instruct_schema import read_jsonl

    path = PROJECT_ROOT / "data" / "instruct" / "splits" / "test.jsonl"
    if not path.exists():
        pytest.skip("splits not frozen")
    chunks, stats = convert_split(read_jsonl(path), tokenizer)
    assert stats.alignment_rate > 0.98
    assert stats.unalignable == []
    assert 0.02 < stats.entity_token_share < 0.30
    for chunk in chunks:
        assert len(chunk.input_ids) == len(chunk.labels)
