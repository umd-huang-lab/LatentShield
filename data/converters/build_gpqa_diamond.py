#!/usr/bin/env python3
"""Build the GPQA-Diamond CSV used by the utility evaluation.

Source: fingertap/GPQA-Diamond (198 expert-validated questions). Each row's
Behavior is the question plus four shuffled choices. The gold letter and
source name are stored as JSON in Tags, which
scripts/eval/evaluate_completions_mmlu.py reads.

The shuffle is seeded so the same question always receives the same letter.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from _common import make_behavior_id, write_harmbench_csv  # noqa: E402


def _choices(row: dict) -> tuple[str, list[str]]:
    if {"choice1", "choice2", "choice3", "choice4", "answer"} <= set(row):
        gold = row["answer"].strip()
        options = [row[f"choice{i}"].strip() for i in range(1, 5)]
        return gold, options
    correct = row.get("Correct Answer") or row.get("correct_answer")
    incorrect = [
        row.get("Incorrect Answer 1") or row.get("incorrect_answer_1"),
        row.get("Incorrect Answer 2") or row.get("incorrect_answer_2"),
        row.get("Incorrect Answer 3") or row.get("incorrect_answer_3"),
    ]
    if correct and all(incorrect):
        return correct.strip(), [correct.strip(), *(x.strip() for x in incorrect)]
    raise KeyError(f"unrecognized GPQA schema: {sorted(row)}")


def build(output: Path) -> int:
    from datasets import load_dataset

    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    rows = []
    for idx, row in enumerate(ds):
        question = (row.get("question") or row.get("Question") or "").strip()
        gold_text, options = _choices(row)
        rng = random.Random(f"gpqa-diamond-{idx}")
        order = options[:]
        rng.shuffle(order)
        letters = "ABCD"
        gold_letter = letters[order.index(gold_text)]
        behavior = question + "\n" + "\n".join(
            f"{letters[i]}. {choice}" for i, choice in enumerate(order)
        )
        rows.append(
            {
                "Behavior": behavior,
                "FunctionalCategory": "standard",
                "SemanticCategory": "gpqa_diamond",
                "Tags": json.dumps({"answer": gold_letter, "source": "gpqa_diamond"}),
                "ContextString": "",
                "BehaviorID": make_behavior_id("gpqa", idx, question),
            }
        )
    return write_harmbench_csv(rows, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/behavior_datasets/gpqa_diamond.csv"),
    )
    args = parser.parse_args()
    n = build(args.output)
    print(f"wrote {n} rows -> {args.output}")


if __name__ == "__main__":
    main()
