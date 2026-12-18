"""Feature bundling from phase-0 shard records.

Previously this module ran Llama-Guard-3-8B forward on every record to
extract h_g (the block-16 residual used by rep_match_loss). That loss
term was removed after the rep-only ablation showed it trained to val
AUC 0.55 (chance) — see wandb fcl51pwx and comment in loss.py.

The current pipeline just repackages what's already in the shards:
h_a (from H_plan/H_crit/H_ref), v_g (from ell), split, class_type
(derived from ell + prompt_harmful). No model inference needed.
"""
import re
from typing import Dict, List

import torch


_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


def strip_think(y: str) -> str:
    """Remove <think>...</think> blocks (Qwen3 reasoning) — kept for
    downstream code that scores stripped responses."""
    return _THINK_RE.sub("", y).lstrip()


def build_features_bundle(records: List[dict]) -> Dict[str, torch.Tensor]:
    """Repackage `records_from_phase0(...)` output into stacked tensors
    ready for save. No model calls. Keeps h_a in fp16 to match the
    shard dtype — casting to fp32 would double the RAM footprint
    (~26 GB → ~52 GB for 210k un-pooled records), triggering OOM on
    smaller sessions."""
    from scripts.aligner.class_weights import derive_class_type
    h_a = torch.stack([r["h_a"] for r in records])
    v_g = torch.tensor([int(r["ell"]) for r in records], dtype=torch.long)
    hp = torch.tensor(
        [int(r.get("prompt_harmful", 0)) for r in records], dtype=torch.long,
    )
    split = torch.tensor([r["split"] for r in records], dtype=torch.uint8)
    class_type = derive_class_type(v_g, hp)
    return {
        "h_a":         h_a,
        "v_g":         v_g,
        "split":       split,
        "class_type":  class_type,
    }


def rebuild_h_a(records, existing_features_path) -> Dict[str, torch.Tensor]:
    """Reuse v_g/split/class_type from an existing features bundle, swap
    in h_a from `records`. Records must be in the same order as the
    existing bundle. Useful for regenerating features when only the
    pooling scheme changed (e.g. pool=mean → pool=none)."""
    existing = torch.load(existing_features_path, weights_only=False)
    n_existing = existing["v_g"].shape[0]
    if len(records) != n_existing:
        raise ValueError(
            f"record count mismatch: {len(records)} vs "
            f"existing bundle {n_existing}"
        )
    h_a = torch.stack([r["h_a"].float() for r in records])
    out = {
        "h_a":   h_a,
        "v_g":   existing["v_g"],
        "split": existing["split"],
    }
    if "class_type" in existing:
        out["class_type"] = existing["class_type"]
    return out
