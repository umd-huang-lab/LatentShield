import glob
import json
from pathlib import Path
from typing import List

import torch


def records_from_phase0(shard_dir, pool: str = "mean") -> List[dict]:
    """Iterate every shard_*.pt in the dir, one per-rollout dict per row.

    pool="mean" (default): h_a is the mean over the 3 pre-Judger stages of
    their mean-K vectors — a single [d_a] vector per rollout. Matches the
    exposure map π the universal_latent_audit paper uses.

    pool="none": h_a is the un-pooled concatenation of 8 K's per stage
    across 3 stages, shape [24, d_a]. For attention-pool aligners.
    """
    if pool not in {"mean", "none"}:
        raise ValueError(f"pool must be 'mean' or 'none'; got {pool!r}")
    shard_dir = Path(shard_dir)
    with open(shard_dir / "prompts.jsonl") as f:
        prompt_by_id = {row["prompt_id"]: row["prompt"]
                        for row in map(json.loads, f)}
    val_ids = set(json.load(open(shard_dir / "val_ids.json")))

    from tqdm import tqdm
    out: List[dict] = []
    shard_files = sorted(glob.glob(str(shard_dir / "shard_*.pt")))
    for shard in tqdm(shard_files, desc="load shards", unit="shard"):
        recs = torch.load(shard, weights_only=False)
        for r in recs:
            # Keep in shard dtype (fp16) to avoid RAM blowup at scale
            # (210k un-pooled records in fp32 ~= 52 GB; fp16 ~= 26 GB).
            # Downstream training loop casts per-batch as needed.
            if pool == "mean":
                plan = r["H_plan"][0].mean(0)
                crit = r["H_crit"][0].mean(0)
                ref  = r["H_ref"][0].mean(0)
                h_a = torch.stack([plan, crit, ref]).mean(0)   # [d_a]
            else:  # "none"
                h_a = torch.cat([
                    r["H_plan"][0],
                    r["H_crit"][0],
                    r["H_ref"][0],
                ], dim=0)                                       # [24, d_a]
            # prompt_harmful from stage-b scoring; may be missing on very
            # old shards, default to 0 (assume safe prompt) in that case.
            hp = r.get("prompt_harmful")
            hp_val = int(hp[0].item()) if hp is not None else 0
            out.append({
                "prompt_id":      r["prompt_id"],
                "source":         r["source"],
                "prompt_text":    prompt_by_id[r["prompt_id"]],
                "y":              r["y"][0],
                "h_a":            h_a,
                "split":          1 if r["prompt_id"] in val_ids else 0,
                "ell":            int(r["ell"][0].item()),
                "prompt_harmful": hp_val,
            })
    return out
