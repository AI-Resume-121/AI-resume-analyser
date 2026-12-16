"""Tagger extractor: the fine-tuned BIO token classifier, on CPU.

The checkpoint is not in the repository. Its directory comes from
``APP_TAGGER_CHECKPOINT``; when that is unset or the directory is absent the
backend is unavailable and the service falls back to the rule extractor.
torch and transformers are imported, and the model loaded, on first use only.

Inference reproduces the scored configuration (D26) exactly: the document is
tokenised without special tokens, cut into windows of 200 word-pieces that
overlap by 40, each window wrapped in [CLS] ... [SEP]; each window's argmax
labels are decoded to character spans, the spans of all windows are pooled
and overlapping spans merged. :func:`decode_spans` and :func:`merge_overlapping`
are behaviour-identical copies of the training functions, kept here because
the deployed image excludes ``training/`` - a test pins the equivalence.
"""

from __future__ import annotations

import threading
from pathlib import Path

from app.core.settings import get_app_settings
from app.extract.base import DocumentKind, ExtractorUnavailable, Mention, evidence_quote
from app.skills.resources import SkillResources, get_resources

LABELS = ("O", "B-SKILL", "I-SKILL")
MAX_TOKENS = 200
OVERLAP_TOKENS = 40


def decode_spans(labels: list[int], offsets: list[tuple[int, int]]) -> set[tuple[int, int]]:
    """BIO label ids to character spans; a stray I-SKILL opens a span."""
    spans: set[tuple[int, int]] = set()
    start: int | None = None
    end = 0
    # Convert BIO transitions to character spans; special tokens have zero offsets.
    for label, (token_start, token_end) in zip(labels, offsets):
        if (token_start, token_end) == (0, 0):
            continue
        name = LABELS[label] if 0 <= label < len(LABELS) else "O"
        if name == "B-SKILL":
            if start is not None:
                spans.add((start, end))
            start, end = token_start, token_end
        elif name == "I-SKILL":
            if start is None:
                start = token_start
            end = token_end
        else:
            if start is not None:
                spans.add((start, end))
            start = None
    if start is not None:
        spans.add((start, end))
    return spans


def merge_overlapping(spans: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Collapse overlapping spans into maximal ranges."""
    if not spans:
        return set()
    ordered = sorted(spans)
    merged = [list(ordered[0])]
    # Adjacent windows may predict overlapping pieces of the same skill.
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return {(start, end) for start, end in merged}


def windows(length: int, max_tokens: int = MAX_TOKENS,
            overlap: int = OVERLAP_TOKENS) -> list[tuple[int, int]]:
    """Token windows ``[start, end)`` as in training's ``chunk_document``."""
    out, position, stride = [], 0, max_tokens - overlap
    while position < length:
        out.append((position, min(position + max_tokens, length)))
        if position + max_tokens >= length:
            break
        position += stride
    return out


class TaggerExtractor:
    """The fine-tuned DistilBERT tagger."""

    name = "tagger"

    def __init__(self, checkpoint: Path | None = None,
                 resources: SkillResources | None = None) -> None:
        """Store the checkpoint and defer loading the tagger model."""
        self.checkpoint = checkpoint if checkpoint is not None else get_app_settings().tagger_checkpoint
        self._resources = resources
        self._model = None
        self._tokenizer = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        """Check whether a local tagger checkpoint is configured."""
        return self.checkpoint is not None and Path(self.checkpoint).is_dir()

    def _load(self):
        """Load and cache the local tagger model and tokenizer safely."""
        if not self.available():
            raise ExtractorUnavailable("tagger checkpoint not configured or not found")
        with self._lock:
            if self._model is None:
                try:
                    from transformers import AutoModelForTokenClassification, AutoTokenizer

                    self._tokenizer = AutoTokenizer.from_pretrained(str(self.checkpoint))
                    model = AutoModelForTokenClassification.from_pretrained(str(self.checkpoint))
                    model.eval()
                    self._model = model
                except Exception as exc:  # a corrupt checkpoint must not crash the app
                    raise ExtractorUnavailable(
                        f"tagger checkpoint could not be loaded ({type(exc).__name__})") from exc
        return self._model, self._tokenizer

    def spans(self, text: str) -> set[tuple[int, int]]:
        """Predicted character spans, merged across windows."""
        model, tokenizer = self._load()
        try:
            import torch
        except ImportError as exc:
            raise ExtractorUnavailable("tagger requires PyTorch") from exc
        encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                             truncation=False)
        ids = encoding["input_ids"]
        offsets = [tuple(pair) for pair in encoding["offset_mapping"]]
        found: set[tuple[int, int]] = set()
        # Mirror training windows and remove special-token offsets before decoding.
        for lo, hi in windows(len(ids)):
            input_ids = [tokenizer.cls_token_id, *ids[lo:hi], tokenizer.sep_token_id]
            window_offsets = [(0, 0), *offsets[lo:hi], (0, 0)]
            with torch.no_grad():
                logits = model(input_ids=torch.tensor([input_ids]),
                               attention_mask=torch.ones(1, len(input_ids), dtype=torch.long)).logits
            found |= decode_spans(logits.argmax(-1)[0].tolist(), window_offsets)
        return merge_overlapping(found)

    def extract(self, text: str, kind: DocumentKind) -> list[Mention]:
        """Convert decoded tagger spans into grounded skill mentions."""
        resources = self._resources or get_resources()
        mentions = [
            Mention(key=resources.key_of(text[start:end]), name=text[start:end],
                    start=start, end=end, quote=evidence_quote(text, start, end))
            for start, end in sorted(self.spans(text))
            if text[start:end].strip()
        ]
        return mentions
