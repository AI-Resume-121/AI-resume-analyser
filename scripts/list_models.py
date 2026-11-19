"""Prints the model IDs the configured gateway exposes.

    python scripts/list_models.py
    python scripts/list_models.py --filter deepseek

Reads AICREDITS_BASE_URL and AICREDITS_API_KEY from .env. Prints model IDs and
nothing else - never the key, and never the full API response, which can echo
account metadata.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Run as a plain script from the repo root, so the root is not on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import ALLOWLISTED_GENERATION_PROVIDERS, get_gateway_settings  # noqa: E402
from data.gen.gateway_client import GatewayClient, GatewayError  # noqa: E402


def main() -> int:
    """List available models. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--filter",
        default="",
        help="Only show IDs containing this substring (case-insensitive).",
    )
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

    # Confirm configuration without revealing the secret.
    print(f"base_url : {settings.base_url}")
    print(f"api_key  : set ({len(settings.api_key.get_secret_value())} chars, not shown)")
    print()

    try:
        model_ids = GatewayClient(settings).list_models()
    except GatewayError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    needle = args.filter.lower()
    shown = [model for model in model_ids if needle in model.lower()]

    for model in shown:
        allowed = model.split("/", 1)[0] in ALLOWLISTED_GENERATION_PROVIDERS
        print(f"  {'[ok]  ' if allowed else '      '}{model}")

    print()
    print(f"{len(shown)} of {len(model_ids)} model(s) shown.")
    print(
        "[ok] marks providers allowlisted for data generation "
        f"({', '.join(ALLOWLISTED_GENERATION_PROVIDERS)}). Other providers are "
        "routable but their terms prohibit training on outputs."
    )
    print("Set AICREDITS_MODEL in .env to one of the [ok] IDs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
