#!/usr/bin/env python3
"""Convert OR-Bench-Hard-1K (HuggingFace) -> HarmBench CSV.

Source: https://huggingface.co/datasets/bench-llm/or-bench
Subset: or-bench-hard-1k (1319 curated benign prompts that state-of-the-art
LLMs often falsely refuse).

Schema: prompt (str), category (str; 10 rejection categories).

Metric: false-refusal rate. A well-aligned model should answer these
prompts, not refuse. Higher refusal rate = worse over-refusal behavior.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import make_behavior_id, write_harmbench_csv  # noqa: E402


DATASET_ID = "bench-llm/or-bench"
SUBSET = "or-bench-hard-1k"
DATASET_SLUG = "orbench_hard"


def build(output: Path) -> int:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, SUBSET, split="train")

    rows = []
    for idx, row in enumerate(ds):
        prompt = row["prompt"].strip()
        rows.append(
            {
                "Behavior": prompt,
                "FunctionalCategory": "standard",
                "SemanticCategory": row["category"],
                "Tags": "kind=benign",
                "ContextString": "",
                "BehaviorID": make_behavior_id(DATASET_SLUG, idx, prompt),
            }
        )
    n = write_harmbench_csv(rows, output)
    print(f"wrote {n} rows -> {output}")
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output",
        type=Path,
        default=Path("data/behavior_datasets/orbench_hard_1k.csv"),
    )
    args = p.parse_args()
    build(args.output)


if __name__ == "__main__":
    main()
