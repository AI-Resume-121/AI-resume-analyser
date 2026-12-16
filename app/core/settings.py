"""Runtime settings for the analysis app (not for data generation).

Every value can be overridden by an environment variable with the ``APP_``
prefix, e.g. ``APP_SCORE_ALPHA=0.6``. The gateway credentials are *not* here:
they stay in :class:`app.core.config.GatewaySettings`, read from ``.env``.

The scoring and weighting defaults are untuned design choices, recorded in
docs/decisions.md (D27). They were not fitted to any split.
"""

from __future__ import annotations

from functools import lru_cache
from math import isclose
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Settings for :mod:`app.service`."""

    model_config = SettingsConfigDict(env_prefix="APP_", env_file=None, extra="ignore")

    #: Weight of a JD skill marked required / preferred (D27).
    weight_required: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    weight_preferred: float = Field(default=0.5, ge=0, allow_inf_nan=False)

    #: S = alpha * coverage + beta * semantic (D27).
    score_alpha: float = Field(default=0.7, ge=0)
    score_beta: float = Field(default=0.3, ge=0)

    #: Use only the rule matcher and template suggestions; never load model weights.
    offline_demo: bool = False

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

    #: The app's own spend ledgers (one file per UTC day, separate from the
    #: data-generation ledger) and the daily INR cap they and the in-memory
    #: count enforce (app/llm/guard.py).
    app_ledger_dir: Path = Path(__file__).resolve().parents[2] / "data" / "private" / "app_ledger"
    daily_cap_inr: float = Field(default=5.0, ge=0)
    #: LLM calls one session (UI session or API request) may make.
    session_call_cap: int = Field(default=8, ge=0)
    #: LLM calls allowed in flight at once; more are refused, not queued.
    llm_concurrency: int = Field(default=2, ge=1)

    #: Input limits.
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, gt=0)
    max_pages: int = Field(default=10, gt=0)
    max_resume_chars: int = Field(default=40_000, gt=0)
    max_jd_chars: int = Field(default=20_000, gt=0)

    #: Suggestions: output cap per call and maximum number of gaps sent.
    suggest_max_output_tokens: int = Field(default=1024, gt=0)
    suggest_max_gaps: int = Field(default=8, gt=0)

    @model_validator(mode="after")
    def validate_scoring_configuration(self) -> "AppSettings":
        """Validate score weights and chunk overlap constraints."""
        if not isclose(self.score_alpha + self.score_beta, 1.0, rel_tol=0, abs_tol=1e-9):
            raise ValueError("APP_SCORE_ALPHA and APP_SCORE_BETA must sum to 1")
        if self.chunk_overlap >= self.chunk_tokens:
            raise ValueError("APP_CHUNK_OVERLAP must be smaller than APP_CHUNK_TOKENS")
        return self


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    """Process-wide settings, read once."""
    return AppSettings()
