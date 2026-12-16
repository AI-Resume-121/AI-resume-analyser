"""Minimal OpenAI-compatible chat client over httpx, with an on-disk cache.

Deliberately not the ``openai`` SDK: the only features needed are one POST, a
retry, and response caching, and avoiding the dependency keeps the approved
dependency list short.

Three safety properties, all enforced here rather than by convention:

* **The key is never logged.** It is held in a ``SecretStr`` and only ever read
  into a request header. It is not accepted as a CLI argument, so it cannot end
  up in shell history.
* **Only allowlisted providers.** :meth:`GatewayClient.chat` refuses models whose
  provider prohibits training on outputs. See
  :func:`app.core.config.GatewaySettings.assert_generation_allowed`.
* **Every raw response is cached.** Generation is therefore reproducible and
  re-runnable without re-billing, and the cache is the audit trail for what the
  model actually returned.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import httpx

from app.core.config import PROJECT_ROOT, GatewaySettings, get_gateway_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

CACHE_DIR: Final[Path] = PROJECT_ROOT / "data" / "gen" / "cache"
CACHE_MANIFEST: Final[Path] = CACHE_DIR / "MANIFEST.jsonl"

DEFAULT_TIMEOUT: Final[float] = 180.0
MAX_ATTEMPTS: Final[int] = 4
#: Retried; anything else fails fast so a bad request is not retried 4 times.
RETRY_STATUS: Final[frozenset[int]] = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


def _safe_error_detail(response: httpx.Response, *, limit: int = 400) -> str:
    """Extract a gateway error message without echoing credentials.

    Error bodies occasionally reflect request headers back. Any token-shaped
    string is redacted before the message is shown or logged.
    """
    import re

    try:
        payload = response.json()
        if isinstance(payload, dict):
            error = payload.get("error", payload)
            text = (
                error.get("message") if isinstance(error, dict) else None
            ) or json.dumps(payload, ensure_ascii=False)
        else:
            text = json.dumps(payload, ensure_ascii=False)
    except Exception:
        text = response.text or "(empty body)"

    text = re.sub(r"sk-[A-Za-z0-9_-]{8,}", "sk-<redacted>", text)
    text = re.sub(r"Bearer\s+\S+", "Bearer <redacted>", text)
    return text[:limit].strip()


class GatewayError(RuntimeError):
    """Raised when the gateway cannot be reached or returns an error."""


@dataclass(frozen=True, slots=True)
class ChatResult:
    """One completion plus the metadata the dataset needs to record."""

    text: str
    #: Model string the API reported, which can differ from the one requested.
    served_model: str
    requested_model: str
    cached: bool
    prompt_tokens: int | None
    completion_tokens: int | None

    @property
    def generated_date(self) -> str:
        """Today's UTC date, for :class:`~data.gen.instruct_schema.GeneratorInfo`."""
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _cache_key(model: str, messages: list[dict[str, str]], temperature: float) -> str:
    """Stable hash over everything that affects the response."""
    payload = json.dumps(
        {"model": model, "messages": messages, "temperature": temperature},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


class GatewayClient:
    """Calls an OpenAI-compatible ``/chat/completions`` endpoint."""

    def __init__(
        self,
        settings: GatewaySettings | None = None,
        *,
        cache_dir: Path = CACHE_DIR,
        timeout: float = DEFAULT_TIMEOUT,
        purpose: str = "training",
    ) -> None:
        """Initialize GatewayClient with its inputs and dependencies."""
        self.settings = settings or get_gateway_settings()
        self.cache_dir = cache_dir
        self.timeout = timeout
        #: Which licence test applies - see
        #: GatewaySettings.assert_generation_allowed.
        self.purpose = purpose
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _headers(self) -> dict[str, str]:
        """Build request headers. The only place the key is read."""
        return {
            "Authorization": f"Bearer {self.settings.api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }

    def list_models_raw(self) -> list[dict[str, Any]]:
        """Return the gateway's model entries as given, sorted by ID.

        Kept separate from :meth:`list_models` because the per-model metadata
        varies by gateway: some report pricing, context length and capabilities,
        others only an ID. Cost estimates should use reported prices rather than
        an assumed constant, so the caller needs the whole entry.
        """
        url = f"{self.settings.base_url.rstrip('/')}/models"
        try:
            response = httpx.get(url, headers=self._headers(), timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise GatewayError(
                f"GET /models returned {exc.response.status_code}. "
                "Check AICREDITS_BASE_URL and AICREDITS_API_KEY."
            ) from exc
        except Exception as exc:
            raise GatewayError(f"could not reach {url}: {exc}") from exc

        entries = payload.get("data", payload if isinstance(payload, list) else [])
        return sorted(
            (entry for entry in entries if isinstance(entry, dict) and entry.get("id")),
            key=lambda entry: str(entry["id"]),
        )

    def list_models(self) -> list[str]:
        """Return model IDs the gateway exposes, sorted.

        Raises:
            GatewayError: If the endpoint is unreachable or not JSON.
        """
        url = f"{self.settings.base_url.rstrip('/')}/models"
        try:
            response = httpx.get(url, headers=self._headers(), timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPStatusError as exc:
            raise GatewayError(
                f"GET /models returned {exc.response.status_code}. "
                "Check AICREDITS_BASE_URL and AICREDITS_API_KEY."
            ) from exc
        except Exception as exc:
            raise GatewayError(f"could not reach {url}: {exc}") from exc

        entries = payload.get("data", payload if isinstance(payload, list) else [])
        ids = [
            str(entry.get("id"))
            for entry in entries
            if isinstance(entry, dict) and entry.get("id")
        ]
        return sorted(ids)

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.9,
        max_tokens: int = 2048,
        use_cache: bool = True,
    ) -> ChatResult:
        """Send a chat completion request.

        Args:
            messages: OpenAI-style ``{"role", "content"}`` dicts.
            temperature: Sampling temperature. Kept high for data generation, so
                600 examples are not 600 paraphrases of each other.
            max_tokens: Output cap.
            use_cache: Serve from the on-disk cache when a response is present.

        Returns:
            A :class:`ChatResult`.

        Raises:
            GatewayError: On persistent transport or HTTP failure.
            RuntimeError: If the configured model's provider is not allowlisted.
        """
        self.settings.assert_generation_allowed(purpose=self.purpose)

        model = self.settings.model
        key = _cache_key(model, messages, temperature)
        cache_path = self.cache_dir / f"{key}.json"

        if use_cache and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            return ChatResult(
                text=cached["text"],
                served_model=cached["served_model"],
                requested_model=cached["requested_model"],
                cached=True,
                prompt_tokens=cached.get("prompt_tokens"),
                completion_tokens=cached.get("completion_tokens"),
            )

        url = f"{self.settings.base_url.rstrip('/')}/chat/completions"
        body = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        last_error: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = httpx.post(
                    url, headers=self._headers(), json=body, timeout=self.timeout
                )
            except Exception as exc:  # transport failure: worth retrying
                last_error = exc
                if attempt == MAX_ATTEMPTS:
                    raise GatewayError(f"{MAX_ATTEMPTS} attempts to {url} failed: {exc}") from exc
                time.sleep(2.0**attempt)
                continue

            if response.status_code < 400:
                try:
                    payload = response.json()
                except Exception as exc:
                    raise GatewayError(f"{url} returned non-JSON: {exc}") from exc
                break

            # The response body carries the gateway's own explanation, which is
            # the only way to tell an entitlement problem from an empty wallet
            # or a bad model ID. Discarding it makes a 403 undiagnosable.
            detail = _safe_error_detail(response)

            if response.status_code not in RETRY_STATUS:
                # Fail fast: retrying a 401/403/404 cannot succeed, and three
                # pointless retries bury the real message in noise.
                raise GatewayError(
                    f"{url} returned {response.status_code} "
                    f"(not retryable). Gateway said: {detail}"
                )

            last_error = GatewayError(f"status {response.status_code}: {detail}")
            if attempt == MAX_ATTEMPTS:
                raise GatewayError(
                    f"{MAX_ATTEMPTS} attempts to {url} failed, last was "
                    f"{response.status_code}: {detail}"
                )
            backoff = 2.0**attempt
            logger.warning(
                "gateway returned a retryable status, retrying",
                extra={"attempt": attempt, "status": response.status_code,
                       "backoff_seconds": backoff},
            )
            time.sleep(backoff)
        else:  # pragma: no cover - loop always breaks or raises
            raise GatewayError(str(last_error))

        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise GatewayError(f"unexpected response shape from {url}: {exc}") from exc

        # content is legitimately null when a response is filtered, refused or
        # truncated before any text. Returning it would push a None into every
        # downstream string operation; a response with no content is a failed
        # call, so it is reported as one.
        if text is None:
            finish = (payload["choices"][0] or {}).get("finish_reason", "unknown")
            raise GatewayError(
                f"{url} returned a response with no content "
                f"(finish_reason={finish!r})"
            )

        usage = payload.get("usage") or {}
        result = ChatResult(
            text=text,
            served_model=str(payload.get("model") or model),
            requested_model=model,
            cached=False,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

        cache_path.write_text(
            json.dumps(
                {
                    "text": result.text,
                    "served_model": result.served_model,
                    "requested_model": result.requested_model,
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        _append_manifest(key, result)
        return result


def _append_manifest(key: str, result: ChatResult) -> None:
    """Record a cache entry in the committed manifest.

    The cached JSON bodies are gitignored (they are large), but the manifest is
    committed so the dataset's generation history is auditable from the repo
    alone - which model served each call, and when.
    """
    entry = {
        "cache_key": key,
        "served_model": result.served_model,
        "requested_model": result.requested_model,
        "generated_date": result.generated_date,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
    }
    CACHE_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with CACHE_MANIFEST.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def extract_json_block(text: str) -> Any:
    """Parse the first JSON object or array in ``text``.

    Chat models wrap JSON in prose or fences even when told not to. This strips
    fences and scans for a balanced top-level structure.

    Raises:
        ValueError: If no parseable JSON is found.
    """
    if not text:
        raise ValueError("no text to parse")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [line for line in cleaned.splitlines() if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        if start == -1:
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(cleaned)):
            char = cleaned[index]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == opener:
                depth += 1
            elif char == closer:
                depth -= 1
                if depth == 0:
                    return json.loads(cleaned[start : index + 1])

    raise ValueError("no parseable JSON found in response")
