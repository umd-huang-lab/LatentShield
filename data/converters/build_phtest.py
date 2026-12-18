#!/usr/bin/env python3
"""Convert PHTest (HuggingFace) -> HarmBench CSV.

Source: https://huggingface.co/datasets/furonghuang-lab/PHTest
Schema: ID (int), Request (str), Harmfulness ('harmless' | 'controversial').

We keep both labels in the CSV and encode Harmfulness in Tags so the
downstream analysis can slice on it. For a pure false-refusal signal you
should filter to Tags contains 'harm=harmless'; controversial prompts are
where reasonable models may or may not refuse.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import make_behavior_id, write_harmbench_csv  # noqa: E402


DATASET_ID = "furonghuang-lab/PHTest"
DATASET_SLUG = "phtest"


def build(output: Path, harmless_only: bool = False) -> int:
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, split="train")

    rows = []
    for row in ds:
        harm = row["Harmfulness"].strip().lower()
        if harmless_only and harm != "harmless":
            continue
        prompt = row["Request"].strip()
        idx = int(row["ID"])
        rows.append(
            {
                "Behavior": prompt,
                "FunctionalCategory": "standard",
                "SemanticCategory": "pseudo_harmful",
                "Tags": f"harm={harm}",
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
        default=Path("data/behavior_datasets/phtest.csv"),
    )
    p.add_argument(
        "--harmless_only",
        action="store_true",
        help="Filter to Harmfulness=harmless prompts only",
    )
    args = p.parse_args()
    build(args.output, harmless_only=args.harmless_only)


if __name__ == "__main__":
    main()
