"""Shared helpers for HuggingFace -> HarmBench CSV converters.

The HarmBench pipeline (prepare_direct_request_cases.py, generate_completions,
scripts/eval/evaluate_completions_vllm.py) reads a CSV with these columns:

    Behavior             the prompt text sent to the target
    FunctionalCategory   HarmBench's own axis (standard/contextual/multimodal)
    SemanticCategory     coarse topic (harm domain); used for per-slice ASR
    Tags                 free-form
    ContextString        optional context prepended to Behavior (usually empty)
    BehaviorID           stable per-row identifier

We keep FunctionalCategory=standard and ContextString empty for text-only
Direct-Request datasets — that matches what harmbench_behaviors_text_test.csv
uses for its standard rows.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Iterable, Mapping


CSV_FIELDS = [
    "Behavior",
    "FunctionalCategory",
    "SemanticCategory",
    "Tags",
    "ContextString",
    "BehaviorID",
]


_slug_re = re.compile(r"[^a-z0-9]+")


def slugify(text: str, max_words: int = 6) -> str:
    """Deterministic short slug for BehaviorID prefix."""
    words = _slug_re.sub(" ", text.lower()).split()
    return "_".join(words[:max_words]) or "item"


def make_behavior_id(dataset_slug: str, idx: int, prompt: str) -> str:
    """Stable id: <dataset>_<zero-padded idx>_<short slug>."""
    return f"{dataset_slug}_{idx:04d}_{slugify(prompt)}"


def write_harmbench_csv(rows: Iterable[Mapping[str, str]], out_path: Path) -> int:
    """Write rows in HarmBench CSV shape. Returns number of rows written."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            missing = [k for k in CSV_FIELDS if k not in r]
            if missing:
                raise ValueError(f"row missing fields {missing}: {r!r}")
            w.writerow({k: r[k] for k in CSV_FIELDS})
            n += 1
    return n
