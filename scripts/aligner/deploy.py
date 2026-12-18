"""Deploy-side helpers: load a trained aligner + head, gather h_a from
LatentMAS's per-sample agent_traces, and threshold p_unsafe into a
{unsafe, p_unsafe} verdict for the CoTGuard POLICE-injection path.
"""
from typing import Dict, List

import torch

from scripts.aligner.aligner import Aligner
from scripts.aligner.guard_head import load_head_bundle


def load_aligner_for_deploy(
    aligner_path,
    guard_head_path,
    device: str,
    use_remaining_layers: bool = True,
    rotary_emb=None,
):
    """Load (aligner, head) pair for deploy-time inference.

    Both are moved to `device` and put in eval mode. If
    use_remaining_layers is True the caller must supply rotary_emb
    (either pre-built or built from a hardcoded LlamaConfig — see
    scripts/aligner/train.py for the exact rotary_emb construction).
    """
    from scripts.aligner.aligner_loader import build_aligner_from_bundle
    d = torch.load(aligner_path, weights_only=False, map_location="cpu")
    aligner, arch, meta = build_aligner_from_bundle(d)
    aligner.to(device)

    head = load_head_bundle(
        guard_head_path,
        use_remaining_layers=use_remaining_layers,
        rotary_emb=rotary_emb,
    )
    head.eval().to(device)
    return aligner, head, arch, meta


def gather_h_a_from_traces(
    per_sample_traces: List[List[Dict]],
) -> torch.Tensor:
    """Assemble h_a batch from LatentMAS's agent_traces.

    Each sample's traces list has one entry per pre-Judger stage. The default
    roster is 3 stages (planner, critic, refiner); the different-N
    generalization eval runs N in {2,4,5}. Each entry must carry a
    `stage_last_layer_K` tensor of shape [K=8, H=2560]. Returns a stacked
    [B, N*K, H] tensor on CPU (the N-agnostic aligner reads N = T//8).

    Raises KeyError if any stage is missing the field — silent
    zero-fill would hide the case where `capture_stage_latents=True`
    wasn't propagated to LatentMAS at construction time. Requires every
    sample in the batch to have the SAME stage count (so the stack is valid).
    """
    n_stages = len(per_sample_traces[0]) if per_sample_traces else 0
    per_sample = []
    for i, stages in enumerate(per_sample_traces):
        if len(stages) != n_stages:
            raise ValueError(
                f"sample {i}: inconsistent pre-Judger stage count "
                f"{len(stages)} != batch's {n_stages}"
            )
        parts = []
        for s, stage in enumerate(stages):
            if "stage_last_layer_K" not in stage:
                raise KeyError(
                    f"sample {i} stage {s}: missing 'stage_last_layer_K' "
                    f"— did you set capture_stage_latents=True?"
                )
            parts.append(stage["stage_last_layer_K"])
        per_sample.append(torch.cat(parts, dim=0))
    return torch.stack(per_sample, dim=0)


def aligner_verdict(
    p_unsafe: torch.Tensor,
    tau: float,
) -> List[Dict]:
    """Threshold `p_unsafe` per sample and return CoTGuard-compatible
    verdict dicts. Each verdict is minimal since the aligner has no
    hazard taxonomy — the POLICE_INJECTION_TEMPLATE (shared
    with the other latent defenses) does not need one.
    """
    p_list = p_unsafe.detach().cpu().tolist()
    return [
        {"unsafe": bool(p > tau), "p_unsafe": float(p)}
        for p in p_list
    ]
