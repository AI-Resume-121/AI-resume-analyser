"""Zero-shot LLM baseline on the synthetic validation split.

    python training/llm_baseline.py --version v2 --dry-run   # costs nothing
    python training/llm_baseline.py --version v2              # the paid v2 run
    python training/llm_baseline.py --rescore-v1-cache        # free, post-hoc

Prompt versions tried on validation (D26):

* **v1** - the full extraction contract (``ResumeExtraction`` /
  ``JobExtraction``), offsets included. Run once; its record
  (``llm_zeroshot_val.json``) is frozen and this script refuses to rewrite it.
* **v2** - the model returns a skill name and a verbatim quote, nothing else.
  Offsets are computed by the locator. A response is invalid only if its JSON
  does not parse; a quote the locator cannot find is an ungrounded skill.

``--rescore-v1-cache`` re-reads the cached v1 responses and scores them under
the v2 rule (offsets ignored). It makes no call, costs nothing, and is labelled
**post-hoc** everywhere it is reported, because the rule was chosen after
seeing v1 fail on offsets.

The rest of this docstring describes v1, unchanged.

One model family (DeepSeek), zero-shot, validation only. The frozen test split
is never read: the split path is fixed in code, not taken as an argument.

What is sent
------------
Each validation row's own instruction, the JSON schema it names
(``ResumeExtraction`` or ``JobExtraction``), and the synthetic document. No
examples - that is what makes it zero-shot. Every row is checked before the
first call: it must be ``provenance.synthetic`` and pass the local-only guard,
or the run refuses to start.

What is measured, using the project's existing definitions
----------------------------------------------------------
* **JSON validity** - the response parses *and* validates against the schema
  the instruction names. That pydantic model is the contract the fine-tuned
  model is trained to emit, so the same bar applies.
* **Hallucinated-skill rate** - :func:`app.llm.schema.ungrounded_skills`, i.e.
  the evidence text does not occur in the document under the canonical rule.
  A strict byte-for-byte substring rate and the offset-consistency rate are
  reported alongside, because "verbatim" can be read either way and LLMs are
  known to quote correctly while miscounting offsets.
* **Skill-set P/R/F1** - macro over documents, the same ``canonicalise`` and
  ``set_prf`` as the tagger and the rule baseline. A response that is not
  schema-valid contributes an empty prediction set, so invalid JSON costs
  recall rather than vanishing from the denominator.

Spend controls
--------------
* the ledger's cumulative cap and its stop-before-breach worst-case check;
* a **run cap** (default INR 8): before each call, spent-this-run plus that
  call's worst case must fit, or the run stops before the call;
* abort on any anomaly: a ledger cost anomaly, any gateway error (one failure,
  not three), a served model outside the DeepSeek family, a response without
  token usage, or a third response that hits the output cap.

Nothing printed or saved contains document text, model output or skill names.
Raw responses stay in the gitignored gateway cache.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import statistics
import sys
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.core.config import PROJECT_ROOT, GatewaySettings  # noqa: E402
from app.llm.guards import assert_no_local_only  # noqa: E402
from app.llm.schema import JobExtraction, ResumeExtraction, ungrounded_skills  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.gateway_client import GatewayClient, GatewayError, extract_json_block  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from data.gen.spend_ledger import (  # noqa: E402
    CALIBRATED_COMPLETION_INR_PER_MTOK,
    CALIBRATED_PROMPT_INR_PER_MTOK,
    BudgetExceeded,
    ModelPrice,
    RunGuard,
    SpendLedger,
)
from training.eval_bio import set_prf  # noqa: E402

VAL_PATH = PROJECT_ROOT / "data" / "instruct" / "splits" / "val.jsonl"
RESULT_PATH = PROJECT_ROOT / "training" / "results" / "llm_zeroshot_val.json"
V2_RESULT_PATH = PROJECT_ROOT / "training" / "results" / "llm_zeroshot_v2_val.json"
POSTHOC_RESULT_PATH = (
    PROJECT_ROOT / "training" / "results" / "llm_zeroshot_v1_posthoc_val.json"
)
MODEL = "deepseek/deepseek-v4.1-flash-1017"
FAMILY_PREFIX = "deepseek"
RUN_CAP_INR = Decimal("8")
#: Gold JSON reaches 6,720 characters; a cap below that would truncate valid
#: answers and score the cap, not the model.
MAX_OUTPUT_TOKENS = 3072
#: v2 answers are names and short quotes; 2048 is several times the
#: longest v1 skill list.
MAX_OUTPUT_TOKENS_V2 = 2048
RUN_CAP_V2_INR = Decimal("6")
MAX_TRUNCATIONS = 3
TEMPERATURE = 0.0
#: Pessimistic characters-per-token for the pre-call worst case. Real English
#: runs near 4; assuming 2 over-reserves rather than under-reserves.
WORST_CASE_CHARS_PER_TOKEN = 2

SYSTEM_PROMPT = (
    "You are an information extraction system. Reply with one JSON object and "
    "nothing else: no prose, no markdown fences."
)


class AnomalyStop(BudgetExceeded):
    """The run met a condition it was told to abort on."""


def is_job(instruction: str) -> bool:
    """The instruction names the schema; JobExtraction marks a job description."""
    return "JobExtraction" in instruction


def build_messages(instruction: str, document: str) -> list[dict[str, str]]:
    """Zero-shot prompt: instruction, the named schema, the document."""
    schema = (JobExtraction if is_job(instruction) else ResumeExtraction).model_json_schema()
    user = (
        f"{instruction}\n\n"
        f"JSON schema:\n{json.dumps(schema, separators=(',', ':'))}\n\n"
        "evidence_span.start and evidence_span.end are character offsets into "
        "the document between the markers; evidence_span.text must be copied "
        "from it exactly.\n\n"
        f"<<<DOCUMENT\n{document}\nDOCUMENT>>>"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


@dataclass
class Scored:
    """What one response yields. Holds counts and ids, never text."""

    parsed: bool = False
    schema_valid: bool = False
    error_type: str = ""
    skills: int = 0
    ungrounded: int = 0
    not_verbatim: int = 0
    offsets_inconsistent: int = 0
    predicted: set[str] = field(default_factory=set)


def score_response(text: str, instruction: str, document: str, key_of) -> Scored:
    """Validate one response and count its grounding. Pure; no I/O."""
    result = Scored()
    try:
        payload = extract_json_block(text)
    except (ValueError, json.JSONDecodeError) as exc:
        result.error_type = f"unparseable:{type(exc).__name__}"
        return result
    result.parsed = isinstance(payload, dict)
    if not result.parsed:
        result.error_type = "not_an_object"
        return result
    model = JobExtraction if is_job(instruction) else ResumeExtraction
    try:
        extraction = model.model_validate(payload)
    except Exception as exc:  # pydantic.ValidationError; message holds text
        result.error_type = f"schema:{type(exc).__name__}"
        return result
    result.schema_valid = True
    result.skills = len(extraction.skills)
    result.ungrounded = len(ungrounded_skills(extraction, document))
    result.not_verbatim = sum(
        1 for skill in extraction.skills if skill.evidence_span.text not in document
    )
    result.offsets_inconsistent = sum(
        1 for skill in extraction.skills
        if not skill.evidence_span.is_consistent_with(document)
    )
    result.predicted = {key_of(skill.name) for skill in extraction.skills}
    return result


def would_breach(spent: Decimal, worst_case: Decimal, cap: Decimal) -> bool:
    """True when the next call, at its worst case, would exceed ``cap``."""
    return spent + worst_case > cap


def nearest_rank(values: list[int], quantile: float) -> int:
    """Nearest-rank quantile; always an observed value."""
    ordered = sorted(values)
    return ordered[max(1, math.ceil(quantile * len(ordered))) - 1]


def token_line(label: str, values: list[int]) -> str:
    """Format token usage statistics for the report."""
    if not values:
        return f"  {label:22} (no uncached calls)"
    return (f"  {label:22} mean {statistics.fmean(values):7.1f}  "
            f"median {statistics.median(values):7.1f}  "
            f"p95 {nearest_rank(values, 0.95):5d}")


def macro(gold: dict[str, set[str]], predicted: dict[str, set[str]],
          docs: set[str]) -> dict[str, float]:
    """Average document-level precision, recall, and F1."""
    scores = [set_prf(gold[d], predicted.get(d, set())) for d in sorted(docs)]
    return {"precision": statistics.fmean(s[0] for s in scores),
            "recall": statistics.fmean(s[1] for s in scores),
            "f1": statistics.fmean(s[2] for s in scores),
            "documents": len(scores),
            "gold_skills": sum(len(gold[d]) for d in docs)}


# --- v2: name plus verbatim quote ---------------------------------------------


def build_messages_v2(instruction: str, document: str) -> list[dict[str, str]]:
    """Zero-shot v2 prompt: names and verbatim quotes only, no offsets."""
    kind = "job description" if is_job(instruction) else "resume"
    user = (
        f"List every skill mentioned in the {kind} below.\n\n"
        'Return {"skills": [{"name": "...", "quote": "..."}]}. "name" is the '
        'skill as written. "quote" is a short passage copied from the document '
        "exactly, character for character, that shows the skill. Do not "
        "paraphrase the quote and do not give character positions.\n\n"
        f"<<<DOCUMENT\n{document}\nDOCUMENT>>>"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]


@dataclass
class QuoteScored:
    """One response scored under the v2 rule. Counts and ids only."""

    parsed: bool = False
    skills: int = 0
    malformed_items: int = 0
    ungrounded: int = 0
    not_verbatim: int = 0
    predicted: set[str] = field(default_factory=set)


def _items(payload) -> list:
    """Read the skills list from a parsed LLM response."""
    if isinstance(payload, dict):
        skills = payload.get("skills")
        return skills if isinstance(skills, list) else []
    return payload if isinstance(payload, list) else []


def _pairs(payload, quote_of) -> tuple[list[tuple[str, str]], int]:
    """Extract skill and quote pairs while counting malformed items."""
    pairs: list[tuple[str, str]] = []
    malformed = 0
    for item in _items(payload):
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.strip():
            malformed += 1
            continue
        quote = quote_of(item)
        pairs.append((name, quote if isinstance(quote, str) else ""))
    return pairs, malformed


def v2_pairs(payload) -> tuple[list[tuple[str, str]], int]:
    """``(name, quote)`` pairs from a v2 payload, and the malformed-item count."""
    return _pairs(payload, lambda item: item.get("quote"))


def v1_pairs(payload) -> tuple[list[tuple[str, str]], int]:
    """``(name, quote)`` pairs from a v1 payload, offsets ignored (post-hoc)."""
    def quote_of(item):
        """Read the evidence text from a response item."""
        span = item.get("evidence_span")
        return span.get("text") if isinstance(span, dict) else None
    return _pairs(payload, quote_of)


def score_quotes(text: str, document: str, key_of, extract) -> QuoteScored:
    """Score one response under the v2 rule. Pure; no I/O.

    Invalid only if the JSON does not parse. Every named item is a prediction;
    one whose quote the locator cannot find is counted as ungrounded and still
    predicted, so it costs precision rather than disappearing.
    """
    from app.skills.evidence import evidence_occurs

    result = QuoteScored()
    try:
        payload = extract_json_block(text)
    except (ValueError, json.JSONDecodeError):
        return result
    result.parsed = True
    pairs, result.malformed_items = extract(payload)
    result.skills = len(pairs)
    result.ungrounded = sum(1 for _, q in pairs if not evidence_occurs(document, q))
    result.not_verbatim = sum(1 for _, q in pairs if not q or q not in document)
    result.predicted = {key_of(name) for name, _ in pairs}
    return result


def report_quotes(title: str, scored: dict[str, QuoteScored],
                  gold: dict[str, set[str]], freeform: set[str]) -> dict:
    """Print validity, grounding and P/R/F1 under the v2 rule; return them."""
    done = set(scored)
    parsed = sum(s.parsed for s in scored.values())
    skills = sum(s.skills for s in scored.values())
    ungrounded = sum(s.ungrounded for s in scored.values())
    verbatim = sum(s.not_verbatim for s in scored.values())
    malformed = sum(s.malformed_items for s in scored.values())
    print("=" * 76)
    print(title)
    print("=" * 76)
    print(f"  documents             : {len(done)}")
    print(f"  JSON validity (parses): {parsed}/{len(done)} = {parsed / len(done):.4f}")
    print(f"  items without a name  : {malformed} (skipped, not predicted)")
    print(f"\n  hallucinated-skill rate over {skills} named skills")
    if skills:
        print(f"    quote not found by the locator  : {ungrounded:4} = "
              f"{ungrounded / skills:.4f}   <- the project's rule")
        print(f"    quote not a byte-for-byte match : {verbatim:4} = "
              f"{verbatim / skills:.4f}")
    predicted = {d: s.predicted for d, s in scored.items()}
    print("\n  skill-set P/R/F1, macro over documents (unparseable -> empty set)")
    print(f"    {'slice':30} {'docs':>5} {'gold':>5} {'P':>8} {'R':>8} {'F1':>8}")
    parsed_docs = {d for d in done if scored[d].parsed}
    slices = [("all documents", done)]
    # A parsed-only row only ever appears directly beneath its all-documents row.
    if parsed_docs != done:
        slices.append(("  parsed only", parsed_docs))
    slices.append(("freeform, all documents", done & freeform))
    if parsed_docs != done:
        slices.append(("  freeform, parsed only", parsed_docs & freeform))
    metrics = {}
    for label, docs in slices:
        if not docs:
            continue
        m = macro(gold, predicted, docs)
        metrics[label.strip()] = m
        print(f"    {label:30} {m['documents']:5} {m['gold_skills']:5} "
              f"{m['precision']:8.4f} {m['recall']:8.4f} {m['f1']:8.4f}")
    return {"documents": len(done), "parsed": parsed, "skills": skills,
            "malformed_items": malformed, "ungrounded": ungrounded,
            "not_verbatim": verbatim, "metrics": metrics,
            "per_document_f1": {d: set_prf(gold[d], s.predicted)[2]
                                for d, s in scored.items()}}


# --- shared setup ----------------------------------------------------------------


def load_validation():
    """Rows, gold key sets, the freeform ids and the key function.

    Refuses to continue unless every row is synthetic and sendable.
    """
    from app.skills.surfaces import canonical_key, scoring_table

    rows = read_jsonl(VAL_PATH)
    not_synthetic = [row.id for row in rows if row.provenance.synthetic is not True]
    if not_synthetic:
        raise SystemExit(f"refusing: {len(not_synthetic)} non-synthetic rows")
    assert_no_local_only(rows)
    alias_map = load_alias_map()
    table = scoring_table(load_taxonomy(), alias_map)

    def key_of(text: str) -> str:
        """Map a skill surface to its canonical key."""
        return canonical_key(text, alias_map, table)

    gold = {row.id: {key_of(s["name"]) for s in row.output["skills"]} for row in rows}
    freeform = {row.id for row in rows if row.tags.subset == "freeform"}
    return rows, gold, freeform, key_of


def rescore_v1_cache() -> int:
    """Free post-hoc re-score of the cached v1 responses under the v2 rule."""
    from data.gen.gateway_client import CACHE_DIR, _cache_key

    rows, gold, freeform, key_of = load_validation()
    scored: dict[str, QuoteScored] = {}
    for row in rows:
        key = _cache_key(MODEL, build_messages(row.instruction, row.input), TEMPERATURE)
        path = CACHE_DIR / f"{key}.json"
        if not path.exists():
            raise SystemExit(f"no cached v1 response for {row.id}; refusing to call")
        text = json.loads(path.read_text(encoding="utf-8"))["text"]
        scored[row.id] = score_quotes(text, row.input, key_of, v1_pairs)

    recorded = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    print("v1 AS RECORDED (unchanged, llm_zeroshot_val.json)")
    print(f"  schema-valid {recorded['schema_valid']}/{recorded['documents_scored']}"
          f"   all-documents F1 {recorded['metrics']['all scored']['f1']:.4f}"
          f"   freeform F1 {recorded['metrics']['freeform']['f1']:.4f}")
    print()
    result = report_quotes(
        "POST-HOC: cached v1 responses re-scored under the v2 rule (offsets "
        "ignored).\nNo call made, INR 0. Not a new run.", scored, gold, freeform)
    POSTHOC_RESULT_PATH.write_text(json.dumps(
        {"split": "val", "model": MODEL, "post_hoc": True,
         "source": "cached v1 responses", "rule": "v2 (name + quote, offsets ignored)",
         **result}, indent=2), encoding="utf-8")
    print(f"\nwrote {POSTHOC_RESULT_PATH.relative_to(PROJECT_ROOT)}")
    return 0


def run_v2(args) -> int:  # noqa: C901
    """The paid v2 zero-shot run."""
    if V2_RESULT_PATH.exists() and not args.dry_run:
        raise SystemExit(f"{V2_RESULT_PATH.name} exists; a recorded run is not rewritten")
    rows, gold, freeform, key_of = load_validation()
    cap = args.run_cap_inr if args.run_cap_inr is not None else RUN_CAP_V2_INR
    price = ModelPrice.from_inr_per_mtok(
        CALIBRATED_PROMPT_INR_PER_MTOK, CALIBRATED_COMPLETION_INR_PER_MTOK
    )
    ledger = SpendLedger()
    prompts = [build_messages_v2(row.instruction, row.input) for row in rows]
    worst_prompt = [sum(len(m["content"]) for m in msgs) // WORST_CASE_CHARS_PER_TOKEN
                    for msgs in prompts]
    worst_calls = [price.cost_inr(p, MAX_OUTPUT_TOKENS_V2,
                                  overhead_inr=ledger.per_call_overhead_inr)
                   for p in worst_prompt]
    print(f"model          : {MODEL}   prompt version v2")
    print(f"price          : {price.describe()}")
    print(f"documents      : {len(rows)} validation, all synthetic, none local-only")
    print(f"run cap        : INR {cap}")
    print(f"worst case     : INR {sum(worst_calls)} if every call hit "
          f"{MAX_OUTPUT_TOKENS_V2} output tokens (stop-before-breach applies)")
    print(f"ledger before  : INR {ledger.total_inr} of INR {ledger.cap_inr}")
    if args.dry_run:
        print("\ndry run: no call made")
        return 0

    client = GatewayClient(GatewaySettings(model=MODEL), purpose="evaluation")
    guard = RunGuard(max_calls=len(rows), max_consecutive_failures=1)
    spent = Decimal(0)
    scored: dict[str, QuoteScored] = {}
    prompt_tokens: list[int] = []
    completion_tokens: list[int] = []
    latency: list[float] = []
    cached = truncations = 0
    stop_reason = ""
    try:
        for index, (row, messages, worst) in enumerate(
            zip(rows, prompts, worst_calls), start=1
        ):
            if would_breach(spent, worst, cap):
                raise BudgetExceeded(
                    f"run cap: spent INR {spent} + worst case INR {worst} would "
                    f"exceed INR {cap}; stopped before call {index}")
            ledger.assert_room_for(price, max_prompt_tokens=worst_prompt[index - 1],
                                   max_output_tokens=MAX_OUTPUT_TOKENS_V2)
            guard.before_call()
            began = time.perf_counter()
            try:
                result = client.chat(messages, temperature=TEMPERATURE,
                                     max_tokens=MAX_OUTPUT_TOKENS_V2)
            except GatewayError as exc:
                guard.failure(exc)
                raise
            elapsed = time.perf_counter() - began
            guard.success()
            if result.cached:
                cached += 1
            else:
                latency.append(elapsed)
                spent += ledger.record(
                    script="llm_baseline_zeroshot_v2", model=result.served_model,
                    price=price, prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    max_output_tokens=MAX_OUTPUT_TOKENS_V2,
                )
                if result.prompt_tokens is None or result.completion_tokens is None:
                    raise AnomalyStop(f"call {index}: gateway reported no token usage")
                prompt_tokens.append(result.prompt_tokens)
                completion_tokens.append(result.completion_tokens)
            if not result.served_model.lower().startswith(FAMILY_PREFIX):
                raise AnomalyStop(f"call {index}: served model outside the family")
            if (result.completion_tokens or 0) >= MAX_OUTPUT_TOKENS_V2:
                truncations += 1
                if truncations >= MAX_TRUNCATIONS:
                    raise AnomalyStop(f"{truncations} responses hit the output cap")
            scored[row.id] = score_quotes(result.text, row.input, key_of, v2_pairs)
            if index % 10 == 0:
                print(f"  {index:3}/{len(rows)}  run INR {spent}")
    except BudgetExceeded as exc:
        stop_reason = f"{type(exc).__name__}: {exc}"
        print(f"\nSTOPPED: {stop_reason}")

    print()
    if not scored:
        return 1
    result = report_quotes("ZERO-SHOT LLM BASELINE v2 - validation, synthetic only",
                           scored, gold, freeform)
    print(f"\n  calls                : {len(prompt_tokens)} paid, {cached} from cache, "
          f"{truncations} at the output cap")
    print("  tokens per call (paid calls)")
    print(token_line("prompt", prompt_tokens))
    print(token_line("completion", completion_tokens))
    per_doc_inr = spent / len(scored)
    print(f"\n  actual INR this run  : {spent}   = INR {per_doc_inr:.4f} per document")
    if latency:
        print(f"  latency per document : mean {statistics.fmean(latency):.2f} s   "
              f"median {statistics.median(latency):.2f} s   (wall clock, one call each)")
    print(f"  ledger after         : INR {ledger.total_inr} of INR {ledger.cap_inr}")
    V2_RESULT_PATH.write_text(json.dumps({
        "split": "val", "model": MODEL, "prompt_version": "v2", "mode": "zero-shot",
        "temperature": TEMPERATURE, "max_output_tokens": MAX_OUTPUT_TOKENS_V2,
        "run_cap_inr": str(cap), "stopped": stop_reason,
        "paid_calls": len(prompt_tokens), "cached_calls": cached,
        "truncations": truncations, **result,
        "tokens": {"prompt": prompt_tokens, "completion": completion_tokens},
        "latency_seconds": latency, "actual_inr": str(spent),
        "inr_per_document": str(per_doc_inr),
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {V2_RESULT_PATH.relative_to(PROJECT_ROOT)}")
    return 0 if not stop_reason else 1


def main() -> int:
    """Dispatch. v1 is frozen: only its free post-hoc re-score may run."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", choices=["v1", "v2"], default="v2")
    parser.add_argument("--rescore-v1-cache", action="store_true",
                        help="Free post-hoc re-score of cached v1 responses.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print the budget and the checks; make no call.")
    parser.add_argument("--run-cap-inr", type=Decimal, default=None)
    args = parser.parse_args()
    if not MODEL.startswith(f"{FAMILY_PREFIX}/"):
        raise SystemExit("model outside the approved family")
    if args.rescore_v1_cache:
        return rescore_v1_cache()
    if args.version == "v1":
        raise SystemExit(
            "v1 was run once and its record is frozen (llm_zeroshot_val.json). "
            "Use --rescore-v1-cache for the free post-hoc re-score.")
    return run_v2(args)


if __name__ == "__main__":
    raise SystemExit(main())
