"""Prints the model IDs the configured gateway exposes, with pricing if given.

    python scripts/list_models.py                    # all, grouped by provider
    python scripts/list_models.py --filter deepseek  # one family
    python scripts/list_models.py --raw deepseek     # full JSON for matches

Reads AICREDITS_BASE_URL and AICREDITS_API_KEY from .env. Prints model metadata
and nothing else - never the key, and never the whole API response, which can
echo account details.

Pricing is shown only when the gateway reports it. Where it does, pass the real
figure to the generator's ``--price-per-mtok`` so the spend cap and the cost
estimate rest on measured prices rather than a placeholder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import ALLOWLISTED_GENERATION_PROVIDERS, get_gateway_settings  # noqa: E402
from data.gen.gateway_client import GatewayClient, GatewayError  # noqa: E402

#: Field names gateways use for prices. Values may be per-token or per-million,
#: and either a number or a string, so they are reported verbatim rather than
#: converted - a silently wrong unit conversion would corrupt the spend cap.
_PRICE_KEYS = ("pricing", "price", "prompt_price", "completion_price",
               "input_price", "output_price", "cost", "rate")
_CONTEXT_KEYS = ("context_length", "context_window", "max_context_tokens", "max_tokens")


def _first_present(entry: dict[str, Any], keys: tuple[str, ...]) -> tuple[str, Any] | None:
    """Return the first (key, value) pair present and non-empty."""
    for key in keys:
        if entry.get(key) not in (None, "", {}, []):
            return key, entry[key]
    return None


def _describe(entry: dict[str, Any]) -> str:
    """One-line summary of a model entry, pricing and context if reported."""
    bits: list[str] = []
    price = _first_present(entry, _PRICE_KEYS)
    if price:
        value = price[1]
        rendered = json.dumps(value, separators=(",", ":")) if isinstance(value, dict) else str(value)
        bits.append(f"{price[0]}={rendered}")
    context = _first_present(entry, _CONTEXT_KEYS)
    if context:
        bits.append(f"{context[0]}={context[1]}")
    owner = entry.get("owned_by")
    if owner and owner not in {"system", "openai"}:
        bits.append(f"owned_by={owner}")
    return "  ".join(bits)


def main() -> int:
    """List available models. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filter", default="", help="Only IDs containing this substring.")
    parser.add_argument("--raw", default="", help="Dump full JSON for IDs matching this substring.")
    args = parser.parse_args()

    settings = get_gateway_settings()
    if not settings.base_url:
        print(
            "AICREDITS_BASE_URL is not set.\n"
            "  1. Copy-Item .env.example .env\n"
            "  2. Fill in AICREDITS_BASE_URL and AICREDITS_API_KEY from your dashboard",
            file=sys.stderr,
        )
        return 2
    if not settings.api_key.get_secret_value():
        print("AICREDITS_API_KEY is not set in .env.", file=sys.stderr)
        return 2

    print(f"base_url : {settings.base_url}")
    print(f"api_key  : set ({len(settings.api_key.get_secret_value())} chars, not shown)")
    print()

    try:
        entries = GatewayClient(settings).list_models_raw()
    except GatewayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.raw:
        needle = args.raw.lower()
        matches = [e for e in entries if needle in str(e["id"]).lower()]
        print(json.dumps(matches, indent=2, sort_keys=True))
        print(f"\n{len(matches)} entry/entries matching {args.raw!r}.")
        return 0

    needle = args.filter.lower()
    shown = [e for e in entries if needle in str(e["id"]).lower()]

    # Grouped by provider prefix so picking a second, different family is easy.
    by_provider: dict[str, list[dict[str, Any]]] = {}
    for entry in shown:
        provider = str(entry["id"]).split("/", 1)[0] if "/" in str(entry["id"]) else "(no prefix)"
        by_provider.setdefault(provider, []).append(entry)

    any_pricing = False
    for provider in sorted(by_provider):
        allowed = provider in ALLOWLISTED_GENERATION_PROVIDERS
        print(f"{provider}/   ({len(by_provider[provider])} model(s))"
              f"{'   [allowlisted for training-data generation]' if allowed else ''}")
        for entry in by_provider[provider]:
            detail = _describe(entry)
            any_pricing = any_pricing or bool(_first_present(entry, _PRICE_KEYS))
            print(f"    {'[ok] ' if allowed else '     '}{entry['id']}"
                  f"{'    ' + detail if detail else ''}")
        print()

    print(f"{len(shown)} of {len(entries)} model(s) shown.")
    print(
        "[ok] marks providers allowlisted for TRAINING-data generation "
        f"({', '.join(ALLOWLISTED_GENERATION_PROVIDERS)}); other providers' terms "
        "prohibit using outputs to train models."
    )
    if not any_pricing:
        print(
            "\nThis gateway's /models does not report pricing. Take the per-token "
            "price from your dashboard and pass it as --price-per-mtok, or leave "
            "the pessimistic default so the cap stays conservative."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
