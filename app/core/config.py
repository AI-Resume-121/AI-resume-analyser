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

#: Models permitted to write *test* documents. A different and weaker test
#: applies here: test documents are never trained on, only evaluated against
#: and committed, so what is needed is permission to redistribute the output -
#: not permission to train on it.
#:
#: Entries are exact model IDs, not provider prefixes, because licences vary
#: within a provider. The same gateway serves Mistral models under the Mistral
#: Research License (non-commercial) and the Mistral AI Non-Production License
#: alongside Apache-2.0 ones, so a "mistralai" prefix would wave through
#: licences we have not checked.
#:
#: Each entry's licence was read from its own Hugging Face model card and
#: cross-checked against the Hub API's `license` field on 2026-11-21:
#:   mistralai/mistral-small-24b-instruct-2501  apache-2.0
#:   microsoft/phi-4                            mit
#:   openai/gpt-oss-120b                        apache-2.0
ALLOWLISTED_TEST_RENDERERS: tuple[str, ...] = (
    "mistralai/mistral-small-24b-instruct-2501",
    "microsoft/phi-4",
    "openai/gpt-oss-120b",
)

#: Exact model IDs that may be called as the *second model family* in the
#: validation comparison (D26 addendum). Kept separate from the
#: ``"evaluation"`` purpose, which stays on the training allowlist so that
#: naming a run "evaluation" can never widen it. Each entry must also be in
#: :data:`ALLOWLISTED_TEST_RENDERERS`, whose licences were checked; outputs are
#: scored, never trained on and never committed.
ALLOWLISTED_SECOND_FAMILY: tuple[str, ...] = (
    "mistralai/mistral-small-24b-instruct-2501",
)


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
        """Reject chunk overlap settings that would consume the whole chunk."""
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

    def assert_generation_allowed(self, *, purpose: str = "training") -> None:
        """Raise unless the configured model may be used for ``purpose``.

        A licence guard, not a quality guard. Two purposes, two tests:

        * ``"training"`` - outputs become training data, so the provider's terms
          must permit training other models. Only
          :data:`ALLOWLISTED_GENERATION_PROVIDERS`.
        * ``"test_rendering"`` - outputs become committed test documents that are
          evaluated against, never trained on. Permission to redistribute is
          enough, so permissively licensed open-weight models in
          :data:`ALLOWLISTED_TEST_RENDERERS` also qualify.
        * ``"evaluation"`` - the model is the system under test: it extracts
          from a synthetic validation document and its output is scored, never
          trained on and never committed. Held to the **training** allowlist,
          not the looser test-rendering one, so naming a run honestly can
          never widen which models may be called.
        * ``"second_family_evaluation"`` - as ``"evaluation"``, for the second
          model family only: the exact IDs in :data:`ALLOWLISTED_SECOND_FAMILY`.
        * ``"serving"`` - the deployed app extracts from a user's document; the
          output is shown to that user, never stored or trained on. Held to the
          training allowlist, like ``"evaluation"``.

        Args:
            purpose: ``"training"``, ``"test_rendering"``, ``"evaluation"`` or
                ``"probe"``.

        Raises:
            RuntimeError: If unconfigured, if ``purpose`` is unknown, or if the
                model is not allowlisted for that purpose.
        """
        if not self.is_configured:
            raise RuntimeError(
                "Gateway is not configured. Set AICREDITS_BASE_URL, "
                "AICREDITS_API_KEY and AICREDITS_MODEL in .env "
                "(discover model IDs with: python scripts/list_models.py)."
            )
        if purpose not in {"training", "test_rendering", "evaluation",
                           "second_family_evaluation", "serving", "probe"}:
            raise RuntimeError(f"unknown purpose {purpose!r}")

        # "probe" is an entitlement check, not content generation: it sends a
        # fixed five-token request whose reply is discarded and never stored or
        # redistributed. Discovering whether a key can reach a model is not a
        # licensed use of that model's output, so the licence allowlist does not
        # apply - but nothing may be generated for the dataset under it.
        if purpose == "probe":
            return

        if self.provider_prefix in ALLOWLISTED_GENERATION_PROVIDERS:
            return
        if purpose == "test_rendering" and self.model in ALLOWLISTED_TEST_RENDERERS:
            return
        if (purpose == "second_family_evaluation" and self.model in ALLOWLISTED_SECOND_FAMILY
                and self.model in ALLOWLISTED_TEST_RENDERERS):
            return

        detail = (
            f"Allowed for training data: provider prefixes "
            f"{ALLOWLISTED_GENERATION_PROVIDERS}."
            if purpose in {"training", "evaluation", "serving"}
            else f"Allowed as the second family: {ALLOWLISTED_SECOND_FAMILY}."
            if purpose == "second_family_evaluation"
            else (
                f"Allowed for test rendering: {ALLOWLISTED_GENERATION_PROVIDERS} "
                f"plus the verified models {ALLOWLISTED_TEST_RENDERERS}."
            )
        )
        raise RuntimeError(
            f"Model {self.model!r} is not allowlisted for {purpose}. {detail} "
            "Anthropic and OpenAI hosted models are routable through this "
            "gateway but their terms prohibit using outputs to train other "
            "models. To add a model here, read its own model card's licence "
            "first - licences vary within a provider."
        )


@lru_cache(maxsize=1)
def get_app_settings() -> AppSettings:
    """Return the process-wide application settings."""
    return AppSettings()


@lru_cache(maxsize=1)
def get_gateway_settings() -> GatewaySettings:
    """Return the process-wide gateway settings."""
    return GatewaySettings()
