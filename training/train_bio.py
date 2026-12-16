"""Fine-tunes a token classifier to tag skill spans, with BIO labels.

Time 20 steps before committing to a run:

    python training/train_bio.py --time-steps 20

Train three seeds and report the mean with a confidence interval:

    python training/train_bio.py --seeds 11 22 33 --epochs 5

Choices that matter, and why:

* **fp16 autocast with a gradient scaler.** On 4 GB this is what makes batch 16
  fit at all. The scaler is required, not optional: fp16 gradients underflow to
  zero without it and the model silently fails to learn.
* **Gradient accumulation** keeps the *effective* batch fixed when the
  per-device batch has to shrink, so a VRAM limit does not silently change the
  optimisation problem.
* **Three seeds, mean and CI, never the best run.** A single run on 490
  documents has seed variance comparable to the differences being measured, so
  one good number is not evidence. The best-of-three is a biased estimate.
* **Metrics are span-level, not token-level.** Token accuracy is inflated by
  the ~88% of tokens labelled O. The reported figure is exact-span precision,
  recall and F1 over decoded entities, which is what the project's other
  baselines are scored on.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.bio_dataset import (  # noqa: E402
    IGNORE_INDEX,
    LABELS,
    BioChunk,
    build_surface_index,
    convert_split,
)

SPLIT_DIR = PROJECT_ROOT / "data" / "instruct" / "splits"
RESULT_DIR = PROJECT_ROOT / "training" / "results"


@dataclass
class RunConfig:
    """Every hyper-parameter, logged with the result for reproducibility."""

    model: str = "distilbert-base-uncased"
    seed: int = 11
    epochs: int = 5
    batch_size: int = 16
    grad_accum: int = 1
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_tokens: int = 200
    overlap: int = 40
    fp16: bool = True

    @property
    def effective_batch(self) -> int:
        """Return batch size after gradient accumulation."""
        return self.batch_size * self.grad_accum


class ChunkDataset(Dataset):
    """BIO chunks as tensors, padded by the collate function."""

    def __init__(self, chunks: list[BioChunk]) -> None:
        """Initialize ChunkDataset with its inputs and dependencies."""
        self.chunks = chunks

    def __len__(self) -> int:
        """Return the number of items in ChunkDataset."""
        return len(self.chunks)

    def __getitem__(self, index: int) -> BioChunk:
        """Return the requested item from ChunkDataset."""
        return self.chunks[index]


def collate(batch: list[BioChunk], pad_id: int) -> dict[str, torch.Tensor]:
    """Pad to the longest chunk in the batch.

    Padded label positions get ``IGNORE_INDEX`` so padding contributes nothing
    to the loss.
    """
    width = max(len(chunk.input_ids) for chunk in batch)
    return {
        "input_ids": torch.tensor(
            [c.input_ids + [pad_id] * (width - len(c.input_ids)) for c in batch]
        ),
        "attention_mask": torch.tensor(
            [c.attention_mask + [0] * (width - len(c.attention_mask)) for c in batch]
        ),
        "labels": torch.tensor(
            [c.labels + [IGNORE_INDEX] * (width - len(c.labels)) for c in batch]
        ),
    }


def set_seed(seed: int) -> None:
    """Seed every generator the run touches."""
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_spans(labels: list[int], offsets: list[tuple[int, int]]) -> set[tuple[int, int]]:
    """Turn a BIO label sequence into character spans.

    An ``I-SKILL`` with no preceding ``B-SKILL`` opens a span rather than being
    discarded: the model can emit it, and silently dropping those would flatter
    precision.
    """
    spans: set[tuple[int, int]] = set()
    start: int | None = None
    end = 0
    for label, (token_start, token_end) in zip(labels, offsets):
        if (token_start, token_end) == (0, 0):
            continue
        name = LABELS[label] if 0 <= label < len(LABELS) else "O"
        if name == "B-SKILL":
            if start is not None:
                spans.add((start, end))
            start, end = token_start, token_end
        elif name == "I-SKILL":
            if start is None:
                start = token_start
            end = token_end
        else:
            if start is not None:
                spans.add((start, end))
            start = None
    if start is not None:
        spans.add((start, end))
    return spans


def span_f1(chunks: list[BioChunk], predictions: list[list[int]]) -> dict[str, float]:
    """Exact-span precision, recall and F1.

    Token accuracy would be inflated by the ~88% of tokens labelled O, so the
    unit here is the entity, matching how the project's other baselines score.
    """
    true_positive = predicted_total = gold_total = 0
    for chunk, predicted in zip(chunks, predictions):
        gold = decode_spans(
            [label if label != IGNORE_INDEX else 0 for label in chunk.labels],
            chunk.offsets,
        )
        found = decode_spans(predicted, chunk.offsets)
        true_positive += len(gold & found)
        predicted_total += len(found)
        gold_total += len(gold)
    precision = true_positive / predicted_total if predicted_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1,
            "gold": gold_total, "predicted": predicted_total}


def load_chunks(split: str, tokenizer, config: RunConfig) -> list[BioChunk]:
    """Convert one frozen split into chunks."""
    chunks, _ = convert_split(
        read_jsonl(SPLIT_DIR / f"{split}.jsonl"), tokenizer,
        surfaces=build_surface_index(),
        max_tokens=config.max_tokens, overlap=config.overlap,
    )
    return chunks


@torch.no_grad()
def evaluate(model, loader, chunks: list[BioChunk], device: str) -> dict[str, float]:
    """Span-level metrics over a split."""
    model.eval()
    predictions: list[list[int]] = []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        predictions.extend(logits.argmax(-1).cpu().tolist())
    trimmed = [
        prediction[: len(chunk.labels)]
        for chunk, prediction in zip(chunks, predictions)
    ]
    return span_f1(chunks, trimmed)


def time_steps(config: RunConfig, steps: int) -> dict[str, float]:
    """Measure seconds per step and peak VRAM before committing to a run."""
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    model = AutoModelForTokenClassification.from_pretrained(
        config.model, num_labels=len(LABELS)
    ).to(device)

    chunks = load_chunks("train", tokenizer, config)
    loader = DataLoader(
        ChunkDataset(chunks), batch_size=config.batch_size, shuffle=True,
        collate_fn=lambda b: collate(b, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device == "cuda")

    model.train()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    durations: list[float] = []
    iterator = iter(loader)

    for step in range(steps + 2):  # two warm-up steps, not timed
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        if device == "cuda":
            torch.cuda.synchronize()
        began = time.perf_counter()
        with torch.autocast(device, dtype=torch.float16,
                            enabled=config.fp16 and device == "cuda"):
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if device == "cuda":
            torch.cuda.synchronize()
        if step >= 2:
            durations.append(time.perf_counter() - began)

    peak = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0.0
    steps_per_epoch = math.ceil(len(chunks) / config.batch_size)
    mean = statistics.fmean(durations)
    return {
        "device": device,
        "chunks": len(chunks),
        "batch_size": config.batch_size,
        "steps_timed": len(durations),
        "seconds_per_step": mean,
        "median_seconds_per_step": statistics.median(durations),
        "peak_vram_gib": peak,
        "steps_per_epoch": steps_per_epoch,
        "projected_epoch_seconds": mean * steps_per_epoch,
    }


def train_one(config: RunConfig) -> dict[str, object]:
    """Train a single seed and return its metrics."""
    _, result = train_one_model(config)
    return result


def train_one_model(
    config: RunConfig, tokenizer=None, *, quiet: bool = False
) -> tuple[object, dict[str, object]]:
    """Train a single seed and return ``(model, metrics)``.

    Separated from :func:`train_one` so the evaluation script can score the
    trained model directly instead of loading a checkpoint. Seeding is
    deterministic, so a retrain under the same config reproduces the model that
    was reported rather than a different one.
    """
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_scheduler

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(config.seed)
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(config.model)
    model = AutoModelForTokenClassification.from_pretrained(
        config.model, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)),
        label2id={label: i for i, label in enumerate(LABELS)},
    ).to(device)

    train_chunks = load_chunks("train", tokenizer, config)
    val_chunks = load_chunks("val", tokenizer, config)
    collate_fn = lambda b: collate(b, tokenizer.pad_token_id)  # noqa: E731
    train_loader = DataLoader(ChunkDataset(train_chunks),
                              batch_size=config.batch_size, shuffle=True,
                              collate_fn=collate_fn)
    val_loader = DataLoader(ChunkDataset(val_chunks),
                            batch_size=config.batch_size, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                  weight_decay=config.weight_decay)
    total = math.ceil(len(train_loader) / config.grad_accum) * config.epochs
    scheduler = get_scheduler("linear", optimizer,
                              num_warmup_steps=int(total * config.warmup_ratio),
                              num_training_steps=total)
    scaler = torch.amp.GradScaler("cuda", enabled=config.fp16 and device == "cuda")

    history: list[dict[str, float]] = []
    skipped_steps = 0
    for epoch in range(config.epochs):
        model.train()
        running = 0.0
        for index, batch in enumerate(train_loader):
            with torch.autocast(device, dtype=torch.float16,
                                enabled=config.fp16 and device == "cuda"):
                loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            scaler.scale(loss / config.grad_accum).backward()
            running += loss.item()
            if (index + 1) % config.grad_accum == 0:
                # GradScaler skips the optimizer step whenever it finds inf or
                # nan in the fp16 gradients, which it routinely does on the
                # first steps while it calibrates the scale. Stepping the
                # scheduler anyway drifts the learning-rate schedule out of
                # sync with the updates actually applied, so the schedule only
                # advances when the scale was not reduced.
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= scale_before:
                    scheduler.step()
                else:
                    skipped_steps += 1
        metrics = evaluate(model, val_loader, val_chunks, device)
        history.append({"epoch": epoch + 1,
                        "train_loss": running / max(len(train_loader), 1),
                        **{k: v for k, v in metrics.items()}})
        if not quiet:
            print(f"  seed {config.seed} epoch {epoch + 1}: "
                  f"loss {history[-1]['train_loss']:.4f}  "
                  f"val F1 {metrics['f1']:.4f} "
                  f"(P {metrics['precision']:.3f} R {metrics['recall']:.3f})")

    if skipped_steps and not quiet:
        print(f"  seed {config.seed}: {skipped_steps} optimizer step(s) skipped "
              f"by the fp16 scaler; the LR schedule did not advance for those.")
    return model, {"config": asdict(config), "history": history,
                   "skipped_steps": skipped_steps,
                   "final": history[-1] if history else {}}


def main() -> int:
    """Time steps or train seeds. Returns an exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--time-steps", type=int, default=0,
                        help="Measure seconds/step over N steps and exit.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    base = RunConfig(model=args.model, epochs=args.epochs,
                     batch_size=args.batch_size, grad_accum=args.grad_accum,
                     learning_rate=args.learning_rate, fp16=not args.no_fp16)

    if not torch.cuda.is_available():
        print("CUDA is not available; refusing to train on CPU silently.",
              file=sys.stderr)
        print("Run with --no-fp16 on CPU only for a smoke test.", file=sys.stderr)

    if args.time_steps:
        result = time_steps(base, args.time_steps)
        print(f"model        : {base.model}")
        print(f"device       : {result['device']}")
        print(f"chunks       : {result['chunks']}  "
              f"batch {result['batch_size']}  "
              f"-> {result['steps_per_epoch']} steps/epoch")
        print(f"fp16         : {base.fp16}")
        print(f"seconds/step : {result['seconds_per_step']:.3f} "
              f"(median {result['median_seconds_per_step']:.3f}, "
              f"n={result['steps_timed']}, 2 warm-up steps excluded)")
        print(f"peak VRAM    : {result['peak_vram_gib']:.2f} GiB")
        print(f"epoch        : ~{result['projected_epoch_seconds']:.1f} s")
        print(f"{base.epochs} epochs x {len(args.seeds)} seeds: "
              f"~{result['projected_epoch_seconds'] * base.epochs * len(args.seeds) / 60:.1f} min")
        return 0

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in args.seeds:
        config = RunConfig(**{**asdict(base), "seed": seed})
        print(f"\n=== seed {seed} ===")
        runs.append(train_one(config))

    scores = [run["final"].get("f1", 0.0) for run in runs]
    mean = statistics.fmean(scores)
    print(f"\n{len(scores)} seeds, val span F1: mean {mean:.4f}")
    if len(scores) > 1:
        deviation = statistics.stdev(scores)
        half = 1.96 * deviation / math.sqrt(len(scores))
        print(f"  sd {deviation:.4f}  95% CI [{mean - half:.4f}, {mean + half:.4f}]")
        print(f"  individual seeds: {[round(s, 4) for s in scores]}")
        print("  Reported figure is the mean across seeds, not the best run: on "
              "490 documents\n  seed variance is comparable to the effects "
              "being measured.")

    slug = base.model.replace("/", "-")
    out = RESULT_DIR / f"bio_{slug}.json"
    out.write_text(json.dumps({"runs": runs, "mean_f1": mean,
                               "seeds": args.seeds}, indent=2), encoding="utf-8")
    print(f"\nwrote {out.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
