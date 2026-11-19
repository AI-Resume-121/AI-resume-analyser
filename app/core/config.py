"""Application and gateway settings, loaded from environment / ``.env``.

Two separate settings objects because the two concerns have different env
prefixes and very different trust levels: ``AppSettings`` is ordinary
configuration, ``GatewaySettings`` holds a secret and is only ever used by the
offline synthetic-data generator - never by the served application.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Provider prefixes whose terms permit training other models on their outputs.
#: The gateway can route to Anthropic and OpenAI models too, but both prohibit
#: using outputs to train competing models, so they are excluded by design.
#: See docs/decisions.md and docs/aicredits_rights_query.md.
ALLOWLISTED_GENERATION_PROVIDERS: tuple[str, ...] = ("deepseek",)


class AppSettings(BaseSettings):
    """Runtime configuration for the analyzer itself."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="APP_",
        extra="ignore",
    )

    alpha: float = Field(default=0.6, ge=0.0, le=1.0, description="Weight on skill overlap.")
    beta: float = Field(default=0.4, ge=0.0, le=1.0, description="Weight on embedding cosine.")

    must_have_weight: float = Field(default=1.0, gt=0.0)
    nice_to_have_weight: float = Field(default=0.4, gt=0.0)

    log_level: str = "INFO"
    database_url: str = "sqlite:///./data/app.db"

    llm_enabled: bool = False
    llm_timeout_seconds: float = Field(default=30.0, gt=0.0)

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    #: Chunk budget in word-pieces. all-MiniLM-L6-v2 truncates silently at 256
    #: (measured in Phase 0), so chunks are capped below that with room for the
    #: [CLS]/[SEP] specials.
    chunk_max_tokens: int = Field(default=200, gt=0, le=254)
    chunk_overlap_tokens: int = Field(default=30, ge=0)

    @model_validator(mode="after")
    def _weights_sum_to_one(self) -> AppSettings:
        """Reject an inconsistent alpha/beta pair rather than silently rescaling."""
        total = self.alpha + self.beta
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"alpha + beta must equal 1.0, got {total!r}")
        return self

    @model_validator(mode="after")
    def _overlap_fits_in_chunk(self) -> AppSettings:
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError(
                "chunk_overlap_tokens must be smaller than chunk_max_tokens, "
                f"got {self.chunk_overlap_tokens} >= {self.chunk_max_tokens}"
            )
        return self


class GatewaySettings(BaseSettings):
    """Credentials for the OpenAI-compatible LLM gateway.

    Used *only* by ``data/gen`` to produce synthetic training data. No real
    resume text is ever sent through this client.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="AICREDITS_",
        extra="ignore",
    )

    base_url: str = ""
    api_key: SecretStr = SecretStr("")
    model: str = ""

    @property
    def is_configured(self) -> bool:
        """True when a base URL, key and model are all present."""
        return bool(self.base_url and self.api_key.get_secret_value() and self.model)

    @property
    def provider_prefix(self) -> str:
        """The ``provider`` part of a ``provider/model`` gateway ID, or ``""``."""
        return self.model.split("/", 1)[0] if "/" in self.model else ""

    def assert_generation_allowed(self) -> None:
        """Raise unless the configured model's provider permits output training.

        This is a licence guard, not a quality guard. Training on outputs from a
        provider that forbids it would make the dataset unusable regardless of
        how good the generations are.
        """
        if not self.is_configured:
            raise RuntimeError(
                "Gateway is not configured. Set AICREDITS_BASE_URL, "
                "AICREDITS_API_KEY and AICREDITS_MODEL in .env "
                "(discover model IDs with: python scripts/list_models.py)."
            )
        if self.provider_prefix not in ALLOWLISTED_GENERATION_PROVIDERS:
            raise RuntimeError(
                f"Model {self.model!r} is not allowlisted for data generation. "
                f"Allowed provider prefixes: {ALLOWLISTED_GENERATION_PROVIDERS}. "
                "Anthropic and OpenAI models are routable through this gateway "
                "but their terms prohibit using outputs to train other models."
            )


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    """Return the process-wide application settings."""
    return AppSettings()


@lru_cache(maxsize=1)
def get_gateway_settings() -> GatewaySettings:
    """Return the process-wide gateway settings."""
    return GatewaySettings()
