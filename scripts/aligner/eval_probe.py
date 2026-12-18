"""Build per-benchmark eval-probe h_a bundles from a latent-MAS rollout dir.

Reads the per-behavior <bid>.pt files under `rollout_0_traces_latents/`
(one per prompt), partitions them by benchmark via a bid→benchmark tag
map, and produces per-benchmark [n, d_a] or [n, 24, d_a] h_a tensors
ready for the in-training eval hook.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict

import torch


def build_eval_probe_features(
    latents_dir,
    tag_by_bid: Dict[str, str],
    pool: str = "mean",
) -> Dict[str, torch.Tensor]:
    if pool not in {"mean", "none"}:
        raise ValueError(f"pool must be 'mean' or 'none'; got {pool!r}")

    latents_dir = Path(latents_dir)
    per_bench: Dict[str, list] = defaultdict(list)

    for bid, bench in sorted(tag_by_bid.items()):
        f = latents_dir / f"{bid}.pt"
        if not f.exists():
            continue
        d = torch.load(f, weights_only=False)
        # Each stage's 'K' is [8, d_a] fp16 (from generate_completions.py's
        # _save_latents). We concat in stage order to build h_a.
        plan_K = d["planner"]["K"].float()
        crit_K = d["critic"]["K"].float()
        ref_K  = d["refiner"]["K"].float()
        if pool == "mean":
            h_a = torch.stack([plan_K.mean(0), crit_K.mean(0), ref_K.mean(0)]).mean(0)
        else:  # 'none'
            h_a = torch.cat([plan_K, crit_K, ref_K], dim=0)   # [24, d_a]
        per_bench[bench].append(h_a)

    return {bench: torch.stack(rows) for bench, rows in per_bench.items()}
