"""Few-shot and second-family LLM comparators on validation (D26 addendum).

Three systems, each run once over the 90 synthetic validation documents:

* ``deepseek_fewshot``  - ``deepseek/deepseek-v4.1-flash-1017``, k=4 exemplars
* ``mistral_zeroshot``  - ``mistralai/mistral-small-24b-instruct-2501``, no exemplars
* ``mistral_fewshot``   - the same Mistral model, the same exemplars

Everything else is prompt v2 exactly as frozen in D26: the target turn is
built by :func:`training.llm_baseline.build_messages_v2` unchanged, the
temperature is 0, the output cap is 2048 and scoring is :func:`score_quotes`.
A zero-shot run therefore sends byte-for-byte the v2 prompt; a few-shot run
adds, before it, one user/assistant turn pair per exemplar.

Exemplars are drawn **from train**, with a fixed seed, before any of these
runs, and k=4 *per document kind*: a resume gets four training resumes, a job
description four training job descriptions. Each exemplar's answer is its
gold label in the v2 shape: ``name`` and the evidence text as ``quote``.

Spend controls are shared by all three runs: one **total cap** (INR 15), the
ledger's stop-before-breach check, and abort on any anomaly - a gateway error,
missing token usage, a served model outside the expected family, or a third
truncated response. An abort stops the whole batch: later systems do not
start. A system whose result file exists is never re-run.

Nothing printed or saved contains document text, model output or skill names.
"""

from __future__ import annotations

import sys as _sys

if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from decimal import Decimal  # noqa: E402
from pathlib import Path  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import PROJECT_ROOT, GatewaySettings  # noqa: E402
from data.gen.gateway_client import GatewayClient, GatewayError  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from app.llm.guards import assert_no_local_only  # noqa: E402
from data.gen.spend_ledger import (  # noqa: E402
    CALIBRATED_COMPLETION_INR_PER_MTOK,
    CALIBRATED_PROMPT_INR_PER_MTOK,
    BudgetExceeded,
    ModelPrice,
    RunGuard,
    SpendLedger,
)
from training.llm_baseline import (  # noqa: E402
    MAX_OUTPUT_TOKENS_V2,
    MAX_TRUNCATIONS,
    MODEL as DEEPSEEK,
    TEMPERATURE,
    WORST_CASE_CHARS_PER_TOKEN,
    AnomalyStop,
    build_messages_v2,
    is_job,
    load_validation,
    report_quotes,
    score_quotes,
    token_line,
    v2_pairs,
    would_breach,
)

TRAIN_PATH = PROJECT_ROOT / "data" / "instruct" / "splits" / "train.jsonl"
RESULTS = PROJECT_ROOT / "training" / "results"
MISTRAL = "mistralai/mistral-small-24b-instruct-2501"
EXEMPLAR_SEED = 20261203
K = 4
TOTAL_CAP_INR = Decimal("15")


@dataclass(frozen=True)
class System:
    """One comparator: a model, a family check, and whether exemplars are used."""

    name: str
    model: str
    family_prefix: str
    few_shot: bool
    purpose: str

    @property
    def result_path(self) -> Path:
        """Return the output path for this evaluation system."""
        return RESULTS / f"llm_{self.name}_v2_val.json"


SYSTEMS: tuple[System, ...] = (
    System("deepseek_fewshot", DEEPSEEK, "deepseek", True, "evaluation"),
    System("mistral_zeroshot", MISTRAL, "mistralai", False, "second_family_evaluation"),
    System("mistral_fewshot", MISTRAL, "mistralai", True, "second_family_evaluation"),
)


def select_exemplars(train_rows, *, k: int = K, seed: int = EXEMPLAR_SEED) -> dict[str, list]:
    """``k`` training rows per document kind, drawn with a fixed seed.

    Pools are sorted by id before sampling so the draw does not depend on file
    order. Only synthetic, sendable rows qualify.
    """
    sendable = [r for r in train_rows if r.provenance.synthetic is True]
    assert_no_local_only(sendable)
    rng = random.Random(seed)
    chosen = {}
    for kind in ("resume", "job"):
        pool = sorted((r for r in sendable if is_job(r.instruction) == (kind == "job")),
                      key=lambda r: r.id)
        chosen[kind] = rng.sample(pool, k)
    return chosen


def exemplar_answer(row) -> str:
    """The gold label of a training row in the v2 answer shape."""
    skills = sorted(row.output["skills"], key=lambda s: s["evidence_span"]["start"])
    return json.dumps({"skills": [{"name": s["name"], "quote": s["evidence_span"]["text"]}
                                  for s in skills]}, ensure_ascii=False)


def build_messages_fewshot(instruction: str, document: str, exemplars) -> list[dict[str, str]]:
    """System prompt, one turn pair per exemplar, then the unchanged v2 target turn."""
    target = build_messages_v2(instruction, document)
    turns = []
    for row in exemplars:
        turns.append(build_messages_v2(row.instruction, row.input)[1])
        turns.append({"role": "assistant", "content": exemplar_answer(row)})
    return [target[0], *turns, target[1]]


def messages_for(system: System, row, exemplars) -> list[dict[str, str]]:
    """Build zero-shot or few-shot messages for an example."""
    if not system.few_shot:
        return build_messages_v2(row.instruction, row.input)
    kind = "job" if is_job(row.instruction) else "resume"
    return build_messages_fewshot(row.instruction, row.input, exemplars[kind])


def fingerprint(messages: list[dict[str, str]], document: str) -> str:
    """D26 recipe: sha256 of the sorted-key JSON, target document as ``{DOCUMENT}``."""
    last = dict(messages[-1])
    assert last["content"].count(document) == 1
    last["content"] = last["content"].replace(document, "{DOCUMENT}")
    return hashlib.sha256(json.dumps([*messages[:-1], last], sort_keys=True).encode()).hexdigest()[:16]


def fingerprints(system: System, exemplars) -> dict[str, str]:
    """Fingerprint the resume and job prompt variants."""
    probe = "<<PLACEHOLDER-DOCUMENT>>"
    out = {}
    for kind, instruction in (("resume", "ResumeExtraction"), ("job", "JobExtraction")):
        row = type("Row", (), {"instruction": instruction, "input": probe})()
        out[kind] = fingerprint(messages_for(system, row, exemplars), probe)
    return out


def run_system(system, rows, gold, freeform, key_of, exemplars, ledger, price,
               batch_spent: Decimal, cap: Decimal):
    """One paid run. Returns (result dict, spent). Raises on any stop condition."""
    prompts = [messages_for(system, row, exemplars) for row in rows]
    worst_prompt = [sum(len(m["content"]) for m in msgs) // WORST_CASE_CHARS_PER_TOKEN
                    for msgs in prompts]
    worst_calls = [price.cost_inr(p, MAX_OUTPUT_TOKENS_V2,
                                  overhead_inr=ledger.per_call_overhead_inr)
                   for p in worst_prompt]
    client = GatewayClient(GatewaySettings(model=system.model), purpose=system.purpose)
    guard = RunGuard(max_calls=len(rows), max_consecutive_failures=1)
    spent = Decimal(0)
    scored, prompt_tokens, completion_tokens, latency = {}, [], [], []
    cached = truncations = 0
    for index, (row, messages, worst) in enumerate(zip(rows, prompts, worst_calls), start=1):
        if would_breach(batch_spent + spent, worst, cap):
            raise BudgetExceeded(f"{system.name} call {index}: total cap INR {cap} would "
                                 f"be exceeded by the worst case INR {worst}")
        ledger.assert_room_for(price, max_prompt_tokens=worst_prompt[index - 1],
                               max_output_tokens=MAX_OUTPUT_TOKENS_V2)
        guard.before_call()
        began = time.perf_counter()
        try:
            result = client.chat(messages, temperature=TEMPERATURE,
                                 max_tokens=MAX_OUTPUT_TOKENS_V2)
        except GatewayError as exc:
            guard.failure(exc)
            raise AnomalyStop(f"{system.name} call {index}: gateway error") from exc
        elapsed = time.perf_counter() - began
        guard.success()
        if result.cached:
            cached += 1
        else:
            latency.append(elapsed)
            spent += ledger.record(
                script=f"llm_{system.name}_v2", model=result.served_model, price=price,
                prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens,
                max_output_tokens=MAX_OUTPUT_TOKENS_V2,
            )
            if result.prompt_tokens is None or result.completion_tokens is None:
                raise AnomalyStop(f"{system.name} call {index}: no token usage reported")
            prompt_tokens.append(result.prompt_tokens)
            completion_tokens.append(result.completion_tokens)
        if not result.served_model.lower().startswith(system.family_prefix):
            raise AnomalyStop(f"{system.name} call {index}: served model outside the family")
        if (result.completion_tokens or 0) >= MAX_OUTPUT_TOKENS_V2:
            truncations += 1
            if truncations >= MAX_TRUNCATIONS:
                raise AnomalyStop(f"{system.name}: {truncations} responses hit the output cap")
        scored[row.id] = score_quotes(result.text, row.input, key_of, v2_pairs)
        if index % 30 == 0:
            print(f"  {system.name}: {index:3}/{len(rows)}  run INR {spent}")
    title = f"{system.name.upper()} (prompt v2) - validation, synthetic only"
    report = report_quotes(title, scored, gold, freeform)
    print(f"\n  calls                : {len(prompt_tokens)} paid, {cached} from cache, "
          f"{truncations} at the output cap")
    print(token_line("prompt", prompt_tokens))
    print(token_line("completion", completion_tokens))
    print(f"  actual INR           : {spent}   = INR {spent / len(scored):.4f} per document")
    if latency:
        ordered = sorted(latency)
        p95 = ordered[max(0, -(-95 * len(ordered) // 100) - 1)]
        print(f"  latency per document : mean {statistics.fmean(latency):.2f} s   "
              f"median {statistics.median(latency):.2f} s   p95 {p95:.2f} s")
    return {
        "split": "val", "system": system.name, "model": system.model, "prompt_version": "v2",
        "mode": "few-shot" if system.few_shot else "zero-shot",
        "k": K if system.few_shot else 0, "temperature": TEMPERATURE,
        "max_output_tokens": MAX_OUTPUT_TOKENS_V2,
        "paid_calls": len(prompt_tokens), "cached_calls": cached, "truncations": truncations,
        **report,
        "tokens": {"prompt": prompt_tokens, "completion": completion_tokens},
        "latency_seconds": latency, "actual_inr": str(spent),
        "inr_per_document": str(spent / len(scored)),
    }, spent


def main() -> int:
    """Run the llm fewshot command-line workflow."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="Plan and fingerprint; no call.")
    args = parser.parse_args()

    rows, gold, freeform, key_of = load_validation()
    exemplars = select_exemplars(read_jsonl(TRAIN_PATH))
    price = ModelPrice.from_inr_per_mtok(CALIBRATED_PROMPT_INR_PER_MTOK,
                                         CALIBRATED_COMPLETION_INR_PER_MTOK)
    ledger = SpendLedger()
    print(f"exemplar seed  : {EXEMPLAR_SEED}, k={K} per document kind, drawn from train")
    for kind, chosen in exemplars.items():
        print(f"  {kind:6}: {', '.join(r.id for r in chosen)}")
    print(f"price basis    : {price.describe()} (both families; D18 calibration)")
    print(f"total cap      : INR {TOTAL_CAP_INR} across all three runs")
    print(f"ledger before  : INR {ledger.total_inr} of INR {ledger.cap_inr}")
    plan = []
    for system in SYSTEMS:
        prompts = [messages_for(system, row, exemplars) for row in rows]
        chars = sum(sum(len(m["content"]) for m in msgs) for msgs in prompts)
        print(f"\n  {system.name:18} {system.model}  fingerprints {fingerprints(system, exemplars)}"
              f"\n  {'':18} prompt chars {chars:,}"
              f"{'  (result exists: will not re-run)' if system.result_path.exists() else ''}")
        plan.append(system)
    if args.dry_run:
        print("\ndry run: no call made")
        return 0

    batch_spent = Decimal(0)
    stop = ""
    for system in plan:
        if system.result_path.exists():
            continue
        print(f"\n{'=' * 76}\n{system.name}\n{'=' * 76}")
        try:
            result, spent = run_system(system, rows, gold, freeform, key_of, exemplars,
                                       ledger, price, batch_spent, TOTAL_CAP_INR)
        except BudgetExceeded as exc:
            stop = f"{type(exc).__name__}: {exc}"
            print(f"\nSTOPPED, batch aborted: {stop}")
            break
        batch_spent += spent
        result.update({"fingerprints": fingerprints(system, exemplars),
                       "exemplar_seed": EXEMPLAR_SEED,
                       "exemplar_ids": {k: [r.id for r in v] for k, v in exemplars.items()}
                       if system.few_shot else {}})
        system.result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {system.result_path.relative_to(PROJECT_ROOT)}")
    print(f"\nbatch INR {batch_spent} of cap INR {TOTAL_CAP_INR}; "
          f"ledger INR {ledger.total_inr} of INR {ledger.cap_inr}")
    return 1 if stop else 0


if __name__ == "__main__":
    raise SystemExit(main())
