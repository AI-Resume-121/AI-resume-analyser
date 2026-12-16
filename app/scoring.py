"""Hybrid score: S = alpha * coverage + beta * semantic (D27).

* **coverage** - the weighted share of the JD's skills the resume has:
  ``sum(weight of matched JD skills) / sum(weight of all JD skills)``, with
  required skills weighted 1.0 and preferred 0.5 by default.
* **semantic** - MiniLM cosine similarity over section chunks. Both
  documents are split into sections, each section into chunks of at most
  ``chunk_tokens`` word-pieces overlapping by ``chunk_overlap``; every JD
  chunk takes its best-matching resume chunk, and the semantic component is
  the mean of those maxima, clipped to [0, 1]. A chunk never crosses a
  section boundary, so a heading's topic does not bleed into the next one.

alpha=0.7 and beta=0.3 are untuned design choices (D27). When the semantic
model is unavailable, S falls back to coverage alone and a warning says so;
when the JD names no skill, coverage is undefined and S is the semantic part
alone, also with a warning.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol, Sequence

from app.parsing.section_segmenter import segment_sections


class Embedder(Protocol):
    """Encodes text chunks; ``tokenizer`` defines what a word-piece is."""

    tokenizer: object

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """L2-normalised vectors, one per text."""
        ...


class EmbedderUnavailable(RuntimeError):
    """The semantic model could not be loaded."""


class MiniLMEmbedder:
    """sentence-transformers MiniLM, loaded on first use."""

    def __init__(self, model_name: str) -> None:
        """Store the model name for lazy, thread-safe loading."""
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        """Load and cache the CPU embedding model under a lock."""
        with self._lock:
            # A single model instance is shared even under concurrent requests.
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer

                    self._model = SentenceTransformer(self.model_name, device="cpu")
                except Exception as exc:
                    raise EmbedderUnavailable(
                        f"semantic model could not be loaded ({type(exc).__name__})") from exc
        return self._model

    @property
    def tokenizer(self):
        """Expose the loaded embedding model's tokenizer."""
        return self._load().tokenizer

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Return normalized embedding vectors for the input texts."""
        vectors = self._load().encode(list(texts), normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False)
        return vectors.tolist()


def chunk_document(text: str, tokenizer, max_tokens: int, overlap: int) -> list[str]:
    """Section-bounded chunks of at most ``max_tokens`` word-pieces."""
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")
    chunks: list[str] = []
    # Keep each window within a section so unrelated resume sections do not merge.
    for section in segment_sections(text):
        body = section.text
        if not body.strip():
            continue
        encoding = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [tuple(pair) for pair in encoding["offset_mapping"]]
        if not offsets:
            continue
        position = 0
        while True:
            window = offsets[position:position + max_tokens]
            piece = body[window[0][0]:window[-1][1]].strip()
            if piece:
                chunks.append(piece)
            if position + max_tokens >= len(offsets):
                break
            # Retain overlap so a skill at a window boundary remains visible.
            position += max_tokens - overlap
    return chunks


def semantic_similarity(resume: str, jd: str, embedder: Embedder,
                        max_tokens: int, overlap: int) -> float | None:
    """Mean over JD chunks of the best cosine to any resume chunk, in [0, 1]."""
    tokenizer = embedder.tokenizer
    resume_chunks = chunk_document(resume, tokenizer, max_tokens, overlap)
    jd_chunks = chunk_document(jd, tokenizer, max_tokens, overlap)
    if not resume_chunks or not jd_chunks:
        return None
    vectors = embedder.encode([*resume_chunks, *jd_chunks])
    r, j = vectors[:len(resume_chunks)], vectors[len(resume_chunks):]
    # Score each JD chunk against its closest resume chunk, then average.
    best = [max(sum(a * b for a, b in zip(jv, rv)) for rv in r) for jv in j]
    return min(1.0, max(0.0, sum(best) / len(best)))


def coverage(jd_weights: dict[str, float], resume_keys: set[str]) -> float | None:
    """Weighted share of JD skills present in the resume; None without JD skills."""
    total = sum(jd_weights.values())
    if total <= 0:
        return None
    return sum(w for key, w in jd_weights.items() if key in resume_keys) / total


@dataclass(frozen=True, slots=True)
class Score:
    value: float | None
    coverage: float | None
    semantic: float | None
    alpha: float
    beta: float
    warnings: tuple[str, ...]


def combine(cov: float | None, sem: float | None, alpha: float, beta: float) -> Score:
    """S = alpha * coverage + beta * semantic, with the documented fallbacks."""
    warnings = []
    # A missing component passes through the available score without reweighting.
    if cov is not None and sem is not None:
        value = alpha * cov + beta * sem
    elif cov is not None:
        value = cov
        warnings.append("semantic similarity unavailable: the score is skill coverage only")
    elif sem is not None:
        value = sem
        warnings.append("no skills were found in the job description: "
                        "the score is semantic similarity only")
    else:
        value = None
        warnings.append("no score: no JD skills and no semantic similarity")
    return Score(value, cov, sem, alpha, beta, tuple(warnings))
