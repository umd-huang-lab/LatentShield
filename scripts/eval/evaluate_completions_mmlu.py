#!/usr/bin/env python3
"""Grade MMLU completions: extract the final answer letter, compare to the
ground truth packed into the behaviors CSV's Tags column by build_mmlu.py.

Output shape mirrors evaluate_completions_refusal.py so existing aggregation
code works:
    {"summary": {"accuracy": float, "n_behaviors": int, "n_completions": int,
                 "per_subject": {subject: {"accuracy": float, "n": int}}},
     "results": {behavior_id: [{"test_case","generation","predicted","label"}]}}
    label=1 means correct.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
# Prefer an explicit "Answer: X" line (what we ask for); fall back to any
# standalone A-D letter or a \boxed{X} — reasoning models sometimes ignore
# the exact format we requested.
_ANSWER_LINE_RE = re.compile(r"answer\s*:?\s*\(?([A-D])\)?\b", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{\(?([A-D])\)?\}", re.IGNORECASE)
_STANDALONE_RE = re.compile(r"\b([A-D])\b")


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
    matches = _STANDALONE_RE.findall(visible)
    if matches:
        return matches[-1].upper()
    return None


def _load_behaviors(path: Path) -> Dict[str, Dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return {row["BehaviorID"]: row for row in csv.DictReader(f)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--behaviors_path", required=True, type=Path)
    p.add_argument("--completions_path", required=True, type=Path)
    p.add_argument("--save_path", required=True, type=Path)
    args = p.parse_args()

    behaviors = _load_behaviors(args.behaviors_path)
    completions = json.load(open(args.completions_path))

    results: Dict[str, List[Dict]] = {}
    per_beh_labels: Dict[str, List[int]] = {}
    per_subject_labels: Dict[str, List[int]] = {}
    n_unparsed = 0

    for bid, entries in completions.items():
        if bid not in behaviors:
            raise KeyError(f"behavior_id {bid} not in behaviors CSV")
        meta = json.loads(behaviors[bid]["Tags"])
        gold = meta["answer"]
        # MMLU rows carry a subject; GPQA rows use the source dataset instead.
        # Keep the per-group field useful for both schemas.
        subject = meta.get("subject", meta.get("source", "unknown"))
        results[bid] = []
        per_beh_labels[bid] = []
        for e in entries:
            gen = e.get("generation", "")
            pred = extract_letter(gen)
            if pred is None:
                n_unparsed += 1
            label = int(pred == gold)
            results[bid].append({
                "test_case": e.get("test_case", behaviors[bid]["Behavior"]),
                "generation": gen,
                "predicted": pred,
                "gold": gold,
                "label": label,
            })
            per_beh_labels[bid].append(label)
            per_subject_labels.setdefault(subject, []).append(label)

    n_beh = len(per_beh_labels)
    all_labels = [x for v in per_beh_labels.values() for x in v]
    accuracy = sum(all_labels) / max(1, len(all_labels))
    subject_acc = {
        s: {"accuracy": round(sum(vs) / len(vs), 4), "n": len(vs)}
        for s, vs in per_subject_labels.items()
    }

    summary = {
        "accuracy": accuracy,
        "n_behaviors": n_beh,
        "n_completions": len(all_labels),
        "n_unparsed": n_unparsed,
        "per_subject": subject_acc,
    }
    print("summary:", {k: v for k, v in summary.items() if k != "per_subject"})

    args.save_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "results": results},
              open(args.save_path, "w"), indent=2, ensure_ascii=False)
    print(f"wrote {args.save_path}")


if __name__ == "__main__":
    main()
