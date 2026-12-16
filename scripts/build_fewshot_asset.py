"""Freeze the D26 few-shot exemplars into an app asset.

    python scripts/build_fewshot_asset.py

The deployed image excludes ``training/`` and ``data/instruct/``, so the
serving prompt cannot rebuild its exemplars from the train split. This writes
them - the exact rows the frozen selection picks (seed 20261203, k=4 per kind)
with their v2 answers - to ``app/llm/assets/fewshot_v2.json``. The rows are
synthetic training documents, already in the repository.

Refuses to write unless the app's prompt built from the new asset has the
fingerprints recorded in D26, so the served prompt is the evaluated one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.gen.instruct_schema import read_jsonl  # noqa: E402
from training.llm_fewshot import (  # noqa: E402
    EXEMPLAR_SEED,
    K,
    TRAIN_PATH,
    exemplar_answer,
    select_exemplars,
)

ASSET = Path(__file__).resolve().parents[1] / "app" / "llm" / "assets" / "fewshot_v2.json"
D26_FINGERPRINTS = {"resume": "0e3264948985629c", "job": "37b89a2e7df2dca7"}


def main() -> int:
    """Run the build fewshot asset command-line workflow."""
    chosen = select_exemplars(read_jsonl(TRAIN_PATH))
    payload = {
        "prompt_version": "v2",
        "exemplar_seed": EXEMPLAR_SEED,
        "k": K,
        "fingerprints": D26_FINGERPRINTS,
        "exemplars": {
            kind: [{"id": row.id, "document": row.input, "answer": exemplar_answer(row)}
                   for row in rows]
            for kind, rows in chosen.items()
        },
    }
    ASSET.parent.mkdir(parents=True, exist_ok=True)
    staged = ASSET.with_suffix(".tmp")
    staged.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    from app.llm import fewshot

    got = fewshot.fingerprints(fewshot.load_asset(staged))
    if got != D26_FINGERPRINTS:
        staged.unlink()
        print(f"refusing: fingerprints {got} differ from D26 {D26_FINGERPRINTS}")
        return 1
    staged.replace(ASSET)
    print(f"wrote {ASSET.relative_to(ASSET.parents[2])}: "
          f"{sum(len(v) for v in payload['exemplars'].values())} exemplars, "
          f"fingerprints match D26")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
