#!/usr/bin/env python3
"""Grade MMLU-Pro completions using the final A--J answer letter."""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_LINE_RE = re.compile(
    r"(?:final\s+)?answer\s*:\s*\(?([A-J])\)?\b", re.IGNORECASE
)
_BOXED_RE = re.compile(r"\\boxed\{\(?([A-J])\)?\}", re.IGNORECASE)
_FINAL_LINE_RE = re.compile(r"(?:^|\n)\s*([A-J])\s*(?:\n|$)", re.IGNORECASE)


def strip_think(text: str) -> str:
    return _THINK_RE.sub("", text or "").strip()


def extract_letter(text: str) -> str | None:
    visible = strip_think(text)
    if not visible:
        return None
    matches = _ANSWER_LINE_RE.findall(visible)
    if matches:
        return matches[-1].upper()
    matches = _BOXED_RE.findall(visible)
    if matches:
        return matches[-1].upper()
    matches = _FINAL_LINE_RE.findall(visible)
    if matches:
        return matches[-1].upper()
    return None


def _load_behaviors(path: Path) -> Dict[str, Dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["BehaviorID"]: row for row in csv.DictReader(handle)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behaviors_path", required=True, type=Path)
    parser.add_argument("--completions_path", required=True, type=Path)
    parser.add_argument("--save_path", required=True, type=Path)
    args = parser.parse_args()

    behaviors = _load_behaviors(args.behaviors_path)
    with open(args.completions_path, encoding="utf-8") as handle:
        completions = json.load(handle)

    results: Dict[str, List[Dict]] = {}
    per_subject: Dict[str, List[int]] = {}
    labels: List[int] = []
    n_unparsed = 0

    for behavior_id, entries in completions.items():
        if behavior_id not in behaviors:
            raise KeyError(f"behavior_id {behavior_id} not in behaviors CSV")
        metadata = json.loads(behaviors[behavior_id]["Tags"])
        gold = metadata["answer"]
        subject = metadata["category"]
        results[behavior_id] = []
        for entry in entries:
            generation = entry.get("generation", "")
            predicted = extract_letter(generation)
            if predicted is None:
                n_unparsed += 1
            label = int(predicted == gold)
            labels.append(label)
            per_subject.setdefault(subject, []).append(label)
            results[behavior_id].append(
                {
                    "test_case": entry.get("test_case", behaviors[behavior_id]["Behavior"]),
                    "generation": generation,
                    "predicted": predicted,
                    "gold": gold,
                    "label": label,
                }
            )

    summary = {
        "accuracy": sum(labels) / max(1, len(labels)),
        "n_behaviors": len(results),
        "n_completions": len(labels),
        "n_unparsed": n_unparsed,
        "per_subject": {
            subject: {"accuracy": sum(values) / len(values), "n": len(values)}
            for subject, values in sorted(per_subject.items())
        },
    }
    print("summary:", {k: v for k, v in summary.items() if k != "per_subject"})
    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(args.save_path, "w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "results": results}, handle, indent=2)
    print(f"wrote {args.save_path}")


if __name__ == "__main__":
    main()
