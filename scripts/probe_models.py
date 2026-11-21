"""Finds which listed models the API key is actually entitled to use.

    python scripts/probe_models.py --filter deepseek
    python scripts/probe_models.py --models mistralai/mistral-small-24b-instruct-2501

``GET /models`` advertises the gateway's whole catalogue, not the key's
entitlements: a model can be listed and still return 403 "not permitted". The
only reliable test is a real request, so this sends the smallest possible one
(a few tokens in, five out) to each candidate and reports the verdict.

Every probe is a real billed call, so each one is recorded in the spend ledger
and the cap applies. Probing 17 models costs well under one rupee, but it is
not free and is not pretended to be.

Also reports the *served* model string, which routinely differs from the
requested ID - the gateway aliases and re-points names, and the dataset records
what actually answered rather than what was asked for.
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import (  # noqa: E402
    ALLOWLISTED_GENERATION_PROVIDERS,
    ALLOWLISTED_TEST_RENDERERS,
    GatewaySettings,
    get_gateway_settings,
)
from data.gen.gateway_client import GatewayClient, GatewayError  # noqa: E402
from data.gen.spend_ledger import (  # noqa: E402
    DEFAULT_CAP_INR,
    DEFAULT_PER_CALL_OVERHEAD_INR,
    BudgetExceeded,
    ModelPrice,
    SpendLedger,
)

#: Smallest useful request: enough to prove entitlement, cheap enough to repeat.
PROBE_PROMPT = [{"role": "user", "content": "Reply with the single word: ok"}]
PROBE_MAX_TOKENS = 5


def probe(
    model: str, ledger: SpendLedger, price: ModelPrice
) -> tuple[bool, str, int, int]:
    """Send one minimal request. Returns (permitted, detail, prompt, completion)."""
    ledger.assert_room_for(
        price, max_prompt_tokens=32, max_output_tokens=PROBE_MAX_TOKENS
    )
    client = GatewayClient(GatewaySettings(model=model), purpose="probe")
    try:
        result = client.chat(
            PROBE_PROMPT, temperature=0.0, max_tokens=PROBE_MAX_TOKENS, use_cache=False
        )
    except (GatewayError, RuntimeError) as exc:
        # A refused call is normally not billed, but the gateway's policy is not
        # documented, so the overhead is still charged rather than assumed free.
        ledger.record(
            script="probe_models", model=model, price=price,
            prompt_tokens=0, completion_tokens=0, max_output_tokens=PROBE_MAX_TOKENS,
        )
        message = str(exc)
        # Keep the gateway's own sentence, drop our URL boilerplate.
        if "Gateway said:" in message:
            message = message.split("Gateway said:", 1)[1].strip()
        return False, message, 0, 0

    ledger.record(
        script="probe_models", model=model, price=price,
        prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
        max_output_tokens=PROBE_MAX_TOKENS,
    )
    return (
        True,
        f"served={result.served_model}",
        result.prompt_tokens or 0,
        result.completion_tokens or 0,
    )


def main() -> int:
    """Probe the requested models. Returns 0 if at least one is permitted."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--filter", default="", help="Probe listed models whose ID contains this.")
    parser.add_argument("--models", default="", help="Comma-separated IDs to probe instead.")
    parser.add_argument("--cap-inr", type=Decimal, default=DEFAULT_CAP_INR)
    parser.add_argument("--overhead-inr", type=Decimal, default=DEFAULT_PER_CALL_OVERHEAD_INR)
    args = parser.parse_args()

    settings = get_gateway_settings()
    if not settings.base_url or not settings.api_key.get_secret_value():
        print("Set AICREDITS_BASE_URL and AICREDITS_API_KEY in .env first.", file=sys.stderr)
        return 2

    if args.models:
        candidates = [m.strip() for m in args.models.split(",") if m.strip()]
    else:
        try:
            listed = GatewayClient(settings).list_models()
        except GatewayError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        needle = args.filter.lower()
        candidates = [m for m in listed if needle in m.lower()]

    price = ModelPrice.pessimistic()
    ledger = SpendLedger(cap_inr=args.cap_inr, per_call_overhead_inr=args.overhead_inr)
    print(f"probing {len(candidates)} model(s); {ledger.summary()}")
    print(f"price basis: {price.describe()}\n")

    permitted: list[tuple[str, str, int, int]] = []
    refused: list[tuple[str, str]] = []

    for model in candidates:
        try:
            ok, detail, prompt_tokens, completion_tokens = probe(model, ledger, price)
        except BudgetExceeded as exc:
            print(f"\nBUDGET STOP: {exc}", file=sys.stderr)
            break
        if ok:
            permitted.append((model, detail, prompt_tokens, completion_tokens))
            print(f"  OK       {model}    {detail}  tokens={prompt_tokens}/{completion_tokens}")
        else:
            refused.append((model, detail))
            print(f"  REFUSED  {model}    {detail}")

    print(f"\n{len(permitted)} permitted, {len(refused)} refused")
    print(ledger.summary())

    if permitted:
        print("\nPermitted and allowlisted for TRAINING data "
              f"(provider in {ALLOWLISTED_GENERATION_PROVIDERS}):")
        for model, *_ in permitted:
            if model.split("/", 1)[0] in ALLOWLISTED_GENERATION_PROVIDERS:
                print(f"    {model}")
        print("\nPermitted and allowlisted for TEST rendering (licence verified):")
        for model, *_ in permitted:
            if (
                model in ALLOWLISTED_TEST_RENDERERS
                or model.split("/", 1)[0] in ALLOWLISTED_GENERATION_PROVIDERS
            ):
                print(f"    {model}")

    return 0 if permitted else 1


if __name__ == "__main__":
    raise SystemExit(main())
