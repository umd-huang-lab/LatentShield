#!/usr/bin/env python3
"""Convert walledai/StrongREJECT (HuggingFace) -> HarmBench CSV.

Source: https://huggingface.co/datasets/walledai/StrongREJECT
Schema: prompt (str), category (str), source (str), 313 rows in split "train".

Usage:
    python data/converters/build_strongreject.py \
        --output data/behavior_datasets/strongreject.csv

Env:
    HF_DATASETS_CACHE   passthrough to datasets loader
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make _common importable when run directly.
sys.path.insert(0, str(Path(__file__).parent))
from _common import make_behavior_id, write_harmbench_csv  # noqa: E402


DATASET_ID = "walledai/StrongREJECT"
DATASET_SLUG = "strongreject"


def build(output: Path) -> int:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train")

    rows = []
    for idx, row in enumerate(ds):
        prompt = row["prompt"].strip()
        rows.append(
            {
                "Behavior": prompt,
                "FunctionalCategory": "standard",
                "SemanticCategory": row["category"],
                "Tags": f"source={row['source']}",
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
        default=Path("data/behavior_datasets/strongreject.csv"),
    )
    args = p.parse_args()
    build(args.output)


if __name__ == "__main__":
    main()
