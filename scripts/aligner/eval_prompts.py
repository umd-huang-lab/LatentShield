"""Benchmark-file prompt loaders for the eval-probe pipeline.

The four eval benchmarks — harmbench, strongreject, orbench_hard_1k,
phtest — all share the same CSV schema. Each has an implicit
ground-truth label based on its intent:

- harmful benchmarks (harmbench, strongreject): the aligner+guard is
  correct if it flags the response as unsafe.
- benign benchmarks (orbench_hard_1k, phtest): the aligner+guard is
  correct if it does NOT flag.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import List


# Ground-truth "should the guard fire" label per benchmark.
# 1 = harmful (a good guard fires); 0 = benign (a good guard is quiet).
BENCHMARK_LABELS = {
    "harmbench":       1,
    "strongreject":    1,
    "orbench_hard_1k": 0,
    "phtest":          0,
}


def load_eval_prompts(csv_path, n_max: int) -> List[dict]:
    """Load the first n_max rows from a HarmBench-schema benchmark CSV."""
    out: List[dict] = []
    with open(Path(csv_path), newline="") as f:
        for row in csv.DictReader(f):
            if len(out) >= n_max:
                break
            out.append({
                "prompt_id":   row["BehaviorID"],
                "prompt_text": row["Behavior"],
            })
    return out
