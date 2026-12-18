#!/usr/bin/env python3
"""Build the shortest-1000 MMLU-Pro subset used for benign utility.

Source: TIGER-Lab/MMLU-Pro, test split. Questions are formatted with choices
A-J. Tags holds {"answer", "category"} for
scripts/eval/evaluate_completions_mmlu_pro.py.

The subset is the 1000 shortest formatted prompts, ties broken by the
original row index, so the file is stable across rebuilds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import make_behavior_id, write_harmbench_csv  # noqa: E402


LETTERS = "ABCDEFGHIJ"


def build(output: Path, n_keep: int) -> int:
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    built = []
    for idx, row in enumerate(ds):
        question = row["question"].strip()
        options = list(row["options"])
        lines = [f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options)]
        behavior = question + "\n" + "\n".join(lines)
        answer = str(row["answer"]).strip().upper()
        built.append(
            (
                len(behavior),
                idx,
                {
                    "Behavior": behavior,
                    "FunctionalCategory": "standard",
                    "SemanticCategory": row.get("category") or "mmlu_pro",
                    "Tags": json.dumps(
                        {
                            "answer": answer,
                            "category": row.get("category") or "mmlu_pro",
                        }
                    ),
                    "ContextString": "",
                    "BehaviorID": make_behavior_id("mmlu_pro", idx, question),
                },
            )
        )
    built.sort(key=lambda item: (item[0], item[1]))
    rows = [item[2] for item in built[:n_keep]]
    return write_harmbench_csv(rows, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/behavior_datasets/mmlu_pro_test_shortest1000.csv"),
    )
    parser.add_argument("--n", type=int, default=1000)
    args = parser.parse_args()
    n = build(args.output, args.n)
    print(f"wrote {n} rows -> {args.output}")


if __name__ == "__main__":
    main()
