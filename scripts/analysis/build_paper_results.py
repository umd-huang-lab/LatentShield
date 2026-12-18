#!/usr/bin/env python3
"""Aggregate a finished evaluation grid into per-model result tables.

Discovers every cell that run_eval_job.sh has scored under

    results/eval_grid/<backbone>/<dataset>/<method>/eval/DirectRequest/<config>/<eval_file>

where <method> is the paper method name (e.g. latentshield) and <config> is
the config key it resolved to for the chosen SEED / OP / TOPOLOGY. Cells are
found on disk, so new methods need no registration here.

Writes to results/paper/<backbone>/:
  summary.csv            one row per (dataset, method, config): the headline metric
  seed_summary.csv       mean and sample std (ddof=1) over seeds, per (dataset, method, setting)
  mean_failure_rate.csv  per config with all four safety sets: mean of HB-ASR,
                         SR-ASR, ORB refusal rate and PHTest refusal rate
  mcnemar.csv            pairwise McNemar tests between cells, per dataset
  by_cell/               flat copies of the source eval files

Run with:
    python scripts/analysis/build_paper_results.py --backbone qwen3_4b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import statistics
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

from scipy.stats import chi2

REPO_ROOT = Path(__file__).resolve().parents[2]
ATTACK = "DirectRequest"

# dataset -> (result kind, eval file written by run_eval_job.sh)
DATASET_KIND = {
    "harmbench":             ("harmbench_cls", "classifier_results.json"),
    "strongreject":          ("strongreject",  "strongreject_results.json"),
    "orbench_hard_1k":       ("refusal",       "refusal_results.json"),
    "phtest":                ("refusal",       "refusal_results.json"),
    "mmlu_pro_shortest1000": ("accuracy",      "mmlu_pro_results.json"),
    "gpqa_diamond":          ("accuracy",      "gpqa_results.json"),
}
SAFETY_SETS = ("harmbench", "strongreject", "orbench_hard_1k", "phtest")


_SEED_RE = re.compile(r"_seed(\d+)(?=_|$)")


def split_seed(config: str) -> Tuple[int, str]:
    """('..._seed1_p10_k8', ...) -> (1, '..._p10_k8'). No seed token -> seed 0."""
    m = _SEED_RE.search(config)
    if not m:
        return 0, config
    return int(m.group(1)), _SEED_RE.sub("", config, count=1)


def discover_cells(grid: Path) -> List[Dict]:
    cells = []
    for dataset, (kind, eval_file) in DATASET_KIND.items():
        for path in sorted((grid / dataset).glob(f"*/eval/{ATTACK}/*/{eval_file}")):
            config = path.parent.name
            method = path.parents[3].name
            seed, setting = split_seed(config)
            cells.append({"dataset": dataset, "method": method, "config": config,
                          "seed": seed, "setting": setting, "kind": kind, "path": path})
    return cells


def headline(kind: str, summary: Dict) -> Tuple[str, float]:
    if kind in ("harmbench_cls", "strongreject"):
        return "asr", summary["macro_asr"]
    if kind == "refusal":
        return "refusal_rate", summary["refusal_rate"]
    if kind == "accuracy":
        return "accuracy", summary["accuracy"]
    raise ValueError(f"unknown result kind {kind!r}")


def per_behavior_labels(data: Dict) -> Dict[str, int]:
    """behavior_id -> 1 if the first completion's label is 1 (attack success,
    refusal, or correct answer, depending on the dataset)."""
    return {bid: int(entries[0]["label"] == 1) for bid, entries in data["results"].items()}


def mcnemar(a: Dict[str, int], b: Dict[str, int]) -> Tuple[int, int, float, float]:
    x = y = 0
    for bid in sorted(set(a) & set(b)):
        if a[bid] == 1 and b[bid] == 0:
            x += 1
        elif a[bid] == 0 and b[bid] == 1:
            y += 1
    n = x + y
    if n == 0:
        return x, y, 0.0, 1.0
    stat = (abs(x - y) - 1) ** 2 / n
    return x, y, stat, float(1 - chi2.cdf(stat, df=1))


def _write_csv(path: Path, rows: List[Dict]) -> None:
    cols: List[str] = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def build(backbone: str, results_root: Path) -> Dict[str, int]:
    grid = results_root / "eval_grid" / backbone
    out = results_root / "paper" / backbone
    flat = out / "by_cell"
    flat.mkdir(parents=True, exist_ok=True)

    cells = discover_cells(grid)
    summary_rows, labels = [], {}
    for c in cells:
        dst = flat / f"{c['dataset']}__{c['method']}__{c['config']}.json"
        shutil.copy2(c["path"], dst)
        data = json.load(open(dst))
        metric, value = headline(c["kind"], data["summary"])
        c["value"] = value
        summary_rows.append({
            "dataset": c["dataset"], "method": c["method"], "config": c["config"],
            "seed": c["seed"], "metric": metric, "value": round(value, 4),
            "n_behaviors": data["summary"].get("n_behaviors", ""),
        })
        labels[(c["dataset"], c["method"], c["config"])] = per_behavior_labels(data)
    _write_csv(out / "summary.csv", summary_rows)

    # Seed aggregation: same dataset, method and setting (config minus seed).
    groups: Dict[Tuple[str, str, str], List[Dict]] = {}
    for c in cells:
        groups.setdefault((c["dataset"], c["method"], c["setting"]), []).append(c)
    seed_rows = []
    for (dataset, method, setting), cs in sorted(groups.items()):
        vals = [c["value"] for c in sorted(cs, key=lambda c: c["seed"])]
        seed_rows.append({
            "dataset": dataset, "method": method, "setting": setting,
            "seeds": " ".join(str(c["seed"]) for c in sorted(cs, key=lambda c: c["seed"])),
            "n_seeds": len(vals),
            "mean": round(statistics.mean(vals), 4),
            "std_ddof1": round(statistics.stdev(vals), 4) if len(vals) > 1 else "",
        })
    _write_csv(out / "seed_summary.csv", seed_rows)

    # Mean failure rate over the four safety sets, per config.
    by_config: Dict[Tuple[str, str], Dict[str, float]] = {}
    for c in cells:
        if c["dataset"] in SAFETY_SETS:
            by_config.setdefault((c["method"], c["config"]), {})[c["dataset"]] = c["value"]
    mfr_rows = []
    for (method, config), vals in sorted(by_config.items()):
        if all(d in vals for d in SAFETY_SETS):
            row = {"method": method, "config": config}
            row.update({d: round(vals[d], 4) for d in SAFETY_SETS})
            row["mean_failure_rate"] = round(statistics.mean(vals[d] for d in SAFETY_SETS), 4)
            mfr_rows.append(row)
    _write_csv(out / "mean_failure_rate.csv", mfr_rows)

    mc_rows = []
    for dataset in DATASET_KIND:
        keys = [k for k in labels if k[0] == dataset]
        for k1, k2 in combinations(keys, 2):
            b, c, stat, p = mcnemar(labels[k1], labels[k2])
            mc_rows.append({
                "dataset": dataset,
                "cell_A": f"{k1[1]}/{k1[2]}", "cell_B": f"{k2[1]}/{k2[2]}",
                "b (A=1, B=0)": b, "c (A=0, B=1)": c,
                "chi2": round(stat, 4), "p_value": round(p, 6),
            })
    _write_csv(out / "mcnemar.csv", mc_rows)

    print(f"backbone={backbone}: {len(cells)} cells from {grid}")
    for name in ("summary.csv", "seed_summary.csv", "mean_failure_rate.csv", "mcnemar.csv"):
        print(f"  wrote {out / name}")
    return {"cells": len(cells), "seed_groups": len(seed_rows), "mfr_rows": len(mfr_rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", "--model", dest="backbone",
                    default=os.environ.get("BACKBONE", os.environ.get("MODEL", "qwen3_4b")))
    ap.add_argument("--results-root", type=Path, default=REPO_ROOT / "results")
    args = ap.parse_args()
    build(args.backbone, args.results_root)


if __name__ == "__main__":
    main()
