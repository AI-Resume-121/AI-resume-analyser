"""Runtime settings for the analysis app (not for data generation).

Every value can be overridden by an environment variable with the ``APP_``
prefix, e.g. ``APP_SCORE_ALPHA=0.6``. The gateway credentials are *not* here:
they stay in :class:`app.core.config.GatewaySettings`, read from ``.env``.

The scoring and weighting defaults are untuned design choices, recorded in
docs/decisions.md (D27). They were not fitted to any split.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Settings for :mod:`app.service`."""

    model_config = SettingsConfigDict(env_prefix="APP_", env_file=None, extra="ignore")

    #: Weight of a JD skill marked required / preferred (D27).
    weight_required: float = Field(default=1.0, ge=0)
    weight_preferred: float = Field(default=0.5, ge=0)

    #: S = alpha * coverage + beta * semantic (D27).
    score_alpha: float = Field(default=0.7, ge=0)
    score_beta: float = Field(default=0.3, ge=0)

    #: Semantic similarity: MiniLM over section chunks of at most
    #: ``chunk_tokens`` word-pieces, consecutive chunks sharing ``chunk_overlap``.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_tokens: int = Field(default=200, gt=0)
    chunk_overlap: int = Field(default=40, ge=0)

    #: Directory of the fine-tuned token-classification checkpoint. Not in the
    #: repo; when unset or absent the tagger is unavailable and the service
    #: falls back to the rule extractor.
    tagger_checkpoint: Path | None = None

    #: LLM extractor: wall-clock limit per call, and output cap (prompt v2).
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_output_tokens: int = Field(default=2048, gt=0)

    #: The app's own spend ledger, separate from the data-generation ledger,
    #: and its cumulative cap in INR. Stage 2 adds the daily and per-session
    #: caps on top; until then this cap is the only spend limit.
    app_ledger_path: Path = Path(__file__).resolve().parents[2] / "data" / "private" / "app_spend_ledger.json"
    app_spend_cap_inr: float = Field(default=5.0, ge=0)


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    """Process-wide settings, read once."""
    return AppSettings()
