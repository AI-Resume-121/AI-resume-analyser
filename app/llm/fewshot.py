"""The frozen few-shot prompt (D26: prompt v2 plus k=4 exemplars per kind).

This module must produce byte-for-byte the messages that were evaluated on
validation. The text below is copied from ``training/llm_baseline.py``
(``SYSTEM_PROMPT`` and ``build_messages_v2``), and the exemplars come from
``app/llm/assets/fewshot_v2.json``, built by ``scripts/build_fewshot_asset.py``.
Tests pin both the equality with the training builder and the D26
fingerprints, so an edit here that changes the prompt fails the suite.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.extract.base import DocumentKind

ASSET_PATH = Path(__file__).resolve().parent / "assets" / "fewshot_v2.json"

SYSTEM_PROMPT = (
    "You are an information extraction system. Reply with one JSON object and "
    "nothing else: no prose, no markdown fences."
)


def target_turn(kind: DocumentKind, document: str) -> dict[str, str]:
    """The v2 user turn, unchanged from D26."""
    label = "job description" if kind == "job" else "resume"
    user = (
        f"List every skill mentioned in the {label} below.\n\n"
        'Return {"skills": [{"name": "...", "quote": "..."}]}. "name" is the '
        'skill as written. "quote" is a short passage copied from the document '
        "exactly, character for character, that shows the skill. Do not "
        "paraphrase the quote and do not give character positions.\n\n"
        f"<<<DOCUMENT\n{document}\nDOCUMENT>>>"
    )
    return {"role": "user", "content": user}


def load_asset(path: Path = ASSET_PATH) -> dict[str, Any]:
    """Load the fixed few-shot examples from an asset file."""
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def default_asset() -> dict[str, Any]:
    """Load and cache the default few-shot asset."""
    return load_asset()


def build_messages(kind: DocumentKind, document: str,
                   asset: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """System prompt, one user/assistant pair per exemplar, then the target."""
    asset = asset or default_asset()
    turns: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    # Each exemplar contributes a user turn followed by its expected assistant answer.
    for exemplar in asset["exemplars"][kind]:
        turns.append(target_turn(kind, exemplar["document"]))
        turns.append({"role": "assistant", "content": exemplar["answer"]})
    turns.append(target_turn(kind, document))
    return turns


def fingerprint(messages: list[dict[str, str]], document: str) -> str:
    """D26 recipe: sha256 of the sorted-key JSON, target document as ``{DOCUMENT}``."""
    last = dict(messages[-1])
    last["content"] = last["content"].replace(document, "{DOCUMENT}")
    blob = json.dumps([*messages[:-1], last], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def fingerprints(asset: dict[str, Any] | None = None) -> dict[str, str]:
    """Return fingerprints identifying the few-shot prompt assets."""
    probe = "<<PLACEHOLDER-DOCUMENT>>"
    return {kind: fingerprint(build_messages(kind, probe, asset), probe)
            for kind in ("resume", "job")}
