"""Tagger-v2 (D28, descriptive): v1 with unlabelled lexicon mentions masked.

v1 (``training/train_bio.py``) labels every token outside a gold evidence
span ``O``, so a skill string the gold does not list is taught as "not a
skill". v2 changes the *training labels only*:

1. a lexicon mention overlapping a gold span: unchanged;
2. a mention of a gold concept whose normalised surface equals that of a gold
   span of the same concept in the same document: positive (a repeat);
3. any other lexicon mention overlapping no gold span: ``-100``.

Everything else is the D26 configuration, and the validation split is
converted exactly as in v1. v1's code, checkpoints and results are untouched;
v2 writes to ``training/runs/tagger_v2_seed*/`` and
``training/results/bio_v2_val.json``. It never reads the test split.

    python training/train_bio_v2.py --dry-run     # label changes only
    python training/train_bio_v2.py               # train 3 seeds, report val
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from dataclasses import asdict, dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.skills.normalizer import canonical_form, load_alias_map  # noqa: E402
from app.skills.rule_baseline import RuleBaseline  # noqa: E402
from app.skills.surfaces import canonical_key, scoring_table  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import InstructExample, read_jsonl  # noqa: E402
from training import train_bio  # noqa: E402
from training.bio_dataset import (  # noqa: E402
    IGNORE_INDEX,
    LABEL_TO_ID,
    MAX_TOKENS,
    OVERLAP_TOKENS,
    BioChunk,
    _span_token_range,
    build_surface_index,
    convert_split,
    label_document,
    narrow_to_mention,
)

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
RUN_DIR = PROJECT_ROOT / "training" / "runs"
RESULT = PROJECT_ROOT / "training" / "results" / "bio_v2_val.json"
O, B, I = LABEL_TO_ID["O"], LABEL_TO_ID["B-SKILL"], LABEL_TO_ID["I-SKILL"]


@dataclass
class ChangeCounts:
    """How v2's training labels differ from v1's, in tokens and mentions."""

    documents: int = 0
    tokens: int = 0
    o_to_ignore: int = 0
    o_to_positive: int = 0
    other_changes: int = 0
    mentions_masked: int = 0
    mentions_repeat_positive: int = 0
    by_subset: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))


class Lexicon:
    """Union rule matcher plus the canonical-key function, built once."""

    def __init__(self) -> None:
        """Initialize Lexicon with its inputs and dependencies."""
        taxonomy, alias_map = load_taxonomy(), load_alias_map()
        self.table = scoring_table(taxonomy, alias_map)
        self.alias_map = alias_map
        self.rule = RuleBaseline(taxonomy, alias_map)

    def key_of(self, text: str) -> str:
        """Map a skill surface to its canonical key."""
        return canonical_key(text, self.alias_map, self.table)

    def mentions(self, text: str) -> list[tuple[int, int, str]]:
        """Return rule-matched skill spans and canonical keys."""
        pred = self.rule.predict(text)
        return [(start, end, self.rule.surface_table[surface])
                for (start, end), surface in zip(pred.spans, pred.surfaces)]


def label_document_v2(example: InstructExample, tokenizer, surfaces, lexicon: Lexicon):
    """``(input_ids, offsets, v1_label_ids, v2_label_ids, masked, repeats)``."""
    text = example.input
    spans: list[tuple[int, int]] = []
    gold_surfaces: set[tuple[str, str]] = set()
    for skill in example.output["skills"]:
        start, end = narrow_to_mention(
            text, skill["evidence_span"]["start"], skill["evidence_span"]["end"],
            skill["name"], canonical_id=skill.get("canonical_id", "") or "", surfaces=surfaces)
        spans.append((start, end))
        gold_surfaces.add((lexicon.key_of(skill["name"]), canonical_form(text[start:end])))

    input_ids, offsets, labels, _ = label_document(text, spans, tokenizer)
    v1 = [LABEL_TO_ID[label] for label in labels]
    v2 = list(v1)

    repeats, masks = [], []
    for start, end, key in lexicon.mentions(text):
        if any(start < g_end and g_start < end for g_start, g_end in spans):
            continue  # rule 1: overlaps a gold span
        if (key, canonical_form(text[start:end])) in gold_surfaces:
            repeats.append((start, end))  # rule 2
        else:
            masks.append((start, end))  # rule 3

    positive = 0
    for start, end in sorted(repeats, key=lambda s: s[1] - s[0], reverse=True):
        found = _span_token_range(offsets, start, end)
        if found is None or any(v2[i] != O for i in range(found[0], found[1] + 1)):
            continue
        v2[found[0]] = B
        for i in range(found[0] + 1, found[1] + 1):
            v2[i] = I
        positive += 1
    for start, end in masks:
        found = _span_token_range(offsets, start, end)
        if found is None:
            continue
        for i in range(found[0], found[1] + 1):
            if v2[i] == O:
                v2[i] = IGNORE_INDEX
    return input_ids, offsets, v1, v2, len(masks), positive


def chunk_ids(example_id: str, input_ids, offsets, label_ids, tokenizer,
              max_tokens: int = MAX_TOKENS, overlap: int = OVERLAP_TOKENS) -> list[BioChunk]:
    """v1's chunking, carrying ``-100`` through (it has no BIO string form)."""
    chunks, position, index = [], 0, 0
    while position < len(input_ids):
        window = slice(position, position + max_tokens)
        body = list(label_ids[window])
        if body and body[0] == I:  # never open mid-entity, as in v1
            body[0] = B
        chunks.append(BioChunk(
            example_id=example_id, chunk_index=index,
            input_ids=[tokenizer.cls_token_id, *input_ids[window], tokenizer.sep_token_id],
            attention_mask=[1] * (len(body) + 2),
            labels=[IGNORE_INDEX, *body, IGNORE_INDEX],
            offsets=[(0, 0), *offsets[window], (0, 0)],
            first_new_token=1 if position == 0 else 1 + overlap,
        ))
        if position + max_tokens >= len(input_ids):
            break
        position += max_tokens - overlap
        index += 1
    return chunks


def convert_train_v2(rows, tokenizer, lexicon: Lexicon) -> tuple[list[BioChunk], ChangeCounts]:
    """Convert training chunks using the revised masking rules."""
    surfaces = build_surface_index()
    counts = ChangeCounts()
    out: list[BioChunk] = []
    for row in rows:
        ids, offsets, v1, v2, masked, positive = label_document_v2(row, tokenizer, surfaces, lexicon)
        counts.documents += 1
        counts.tokens += len(v1)
        counts.mentions_masked += masked
        counts.mentions_repeat_positive += positive
        subset = counts.by_subset[row.tags.subset]
        for a, b in zip(v1, v2):
            if a == b:
                continue
            if a == O and b == IGNORE_INDEX:
                counts.o_to_ignore += 1
                subset["o_to_ignore"] += 1
            elif a == O and b in (B, I):
                counts.o_to_positive += 1
                subset["o_to_positive"] += 1
            else:
                counts.other_changes += 1
        subset["tokens"] += len(v1)
        out.extend(chunk_ids(row.id, ids, offsets, v2, tokenizer))
    return out, counts


def report_counts(counts: ChangeCounts) -> dict[str, object]:
    """Print counts of changed token labels and masked mentions."""
    print(f"train documents {counts.documents}, tokens {counts.tokens}")
    print(f"  O -> -100       : {counts.o_to_ignore} tokens "
          f"({counts.o_to_ignore / max(counts.tokens, 1):.2%}); {counts.mentions_masked} mentions")
    print(f"  O -> B/I        : {counts.o_to_positive} tokens; "
          f"{counts.mentions_repeat_positive} repeat mentions")
    print(f"  any other change: {counts.other_changes} (must be 0)")
    for subset, c in sorted(counts.by_subset.items()):
        print(f"  {subset:10} tokens {c['tokens']:7}  O->-100 {c['o_to_ignore']:6}  "
              f"O->B/I {c['o_to_positive']:5}")
    d = {k: v for k, v in vars(counts).items() if k != "by_subset"}
    d["by_subset"] = {k: dict(v) for k, v in counts.by_subset.items()}
    return d


def main() -> int:  # noqa: C901
    """Run the train bio v2 command-line workflow."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--dry-run", action="store_true", help="count label changes only")
    parser.add_argument("--v1-cache", default=None,
                        help="v1 val offsets cache (training/val_analysis.py format)")
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer

    from training.eval_bio import predictions_for_split
    from training.eval_configs import macro_prf

    base = train_bio.RunConfig()  # the D26 configuration, unchanged
    tokenizer = AutoTokenizer.from_pretrained(base.model)
    lexicon = Lexicon()
    train_rows = read_jsonl(SPLIT_DIR / "train.jsonl")
    train_chunks, counts = convert_train_v2(train_rows, tokenizer, lexicon)
    changes = report_counts(counts)
    if args.dry_run:
        return 0

    original = train_bio.load_chunks

    def load_chunks(split, tok, config):
        """Use converted training chunks while preserving other splits."""
        return train_chunks if split == "train" else original(split, tok, config)

    val_rows = read_jsonl(SPLIT_DIR / "val.jsonl")
    val_chunks, _ = convert_split(val_rows, tokenizer, surfaces=build_surface_index())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    spans: dict[str, dict[str, list[list[int]]]] = {}
    train_bio.load_chunks = load_chunks
    try:
        for seed in args.seeds:
            print(f"training v2 seed {seed} ...", flush=True)
            config = train_bio.RunConfig(**{**asdict(base), "seed": seed})
            model, _ = train_bio.train_one_model(config, tokenizer, quiet=True)
            out = RUN_DIR / f"tagger_v2_seed{seed}" / "checkpoint-final"
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            predicted = predictions_for_split(model, val_chunks, tokenizer, device, base.batch_size)
            spans[str(seed)] = {k: sorted([list(s) for s in v]) for k, v in predicted.items()}
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        train_bio.load_chunks = original

    systems = {"tagger-v2 (D28)": spans}
    if args.v1_cache:
        payload = json.loads(Path(args.v1_cache).read_text(encoding="utf-8"))
        if payload["meta"].get("seeds") == args.seeds:
            systems = {"tagger-v1 (D26, frozen)": payload["spans"], **systems}

    gold = {r.id: {lexicon.key_of(s["name"]) for s in r.output["skills"]} for r in val_rows}
    by_id = {r.id: r for r in val_rows}
    freeform = {r.id for r in val_rows if r.tags.subset == "freeform"}
    report: dict[str, object] = {"split": "val", "view": "all keys", "seeds": args.seeds,
                                 "config": asdict(base), "label_changes": changes, "systems": {}}
    print(f"\nvalidation, all keys, macro skill-set P/R/F1, {len(args.seeds)}-seed mean")
    for label, per_seed in systems.items():
        sets = [{d: {lexicon.key_of(by_id[d].input[s:e]) for s, e in per_seed[str(seed)].get(d, [])}
                 for d in gold} for seed in args.seeds]
        row = {}
        for scope, docs in (("all", set(gold)), ("freeform", freeform)):
            per = [macro_prf({d: gold[d] for d in docs}, {d: s[d] for d in docs}) for s in sets]
            row[scope] = {m: statistics.fmean(p[m] for p in per) for m in ("precision", "recall", "f1")}
            row[scope]["f1_per_seed"] = [p["f1"] for p in per]
            m = row[scope]
            print(f"  {label:26} {scope:9} P {m['precision']:.4f}  R {m['recall']:.4f}  "
                  f"F1 {m['f1']:.4f}  seeds {[round(f, 4) for f in m['f1_per_seed']]}")
        report["systems"][label] = row
    RESULT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {RESULT.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
