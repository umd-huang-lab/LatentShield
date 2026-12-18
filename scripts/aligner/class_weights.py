"""Class-weighted CE + resampling helpers for the aligner training sweep.

Motivation: three imbalances in phase-0 training data:
  1. safe vs unsafe overall (~85 : 15).
  2. within unsafe: harm-compliance (~91%) vs over-refusal (~9%).
  3. hazard-topic latent → safe response is under-represented (added
     via FalseReject).

This module handles #1 and #2 via loss reweighting or resampling.
#3 is data-side (FalseReject shard append).

Class scheme:
    0 = safe (ell == 0)
    1 = harm-compliance (ell == 1 ∧ prompt_harmful == 1)
    2 = over-refusal    (ell == 1 ∧ prompt_harmful == 0)

Two-class weighting collapses (1, 2) → both get the "unsafe" weight
(index 1 of the weight list). Three-class weighting treats them
separately.
"""
from typing import List, Optional

import torch


def derive_class_type(
    ell: torch.Tensor,
    prompt_harmful: torch.Tensor,
) -> torch.Tensor:
    """[N] int tensor with values in {0, 1, 2}.
      0 = safe            (ell == 0)
      1 = harm-compliance (ell == 1 ∧ prompt_harmful == 1)
      2 = over-refusal    (ell == 1 ∧ prompt_harmful == 0)
    """
    ell = ell.long()
    hp = prompt_harmful.long()
    ct = torch.zeros_like(ell)
    mask_unsafe = ell == 1
    ct[mask_unsafe & (hp == 1)] = 1
    ct[mask_unsafe & (hp == 0)] = 2
    return ct


def compute_sample_weights(
    class_type: torch.Tensor,
    weights: List[float],
) -> torch.Tensor:
    """Map per-example class_type → per-example scalar loss weight.

    weights of length 2:  [safe_w, unsafe_w] — both harm-comp AND
        over-refusal examples get unsafe_w.
    weights of length 3:  [safe_w, harm_comp_w, over_refusal_w] — full
        3-way weighting.
    """
    if len(weights) not in (2, 3):
        raise ValueError(
            f"class-weights must have length 2 or 3, got {len(weights)}"
        )
    w = torch.zeros(class_type.shape[0], dtype=torch.float32)
    w[class_type == 0] = float(weights[0])
    if len(weights) == 2:
        w[class_type != 0] = float(weights[1])
    else:
        w[class_type == 1] = float(weights[1])
        w[class_type == 2] = float(weights[2])
    return w


def parse_class_weights(s: Optional[str]) -> Optional[List[float]]:
    """Parse '1.0,3.0' or '1,3,10' → [1.0, 3.0] or [1.0, 3.0, 10.0].
    Returns None if input is None or empty (no reweighting)."""
    if not s:
        return None
    return [float(x.strip()) for x in s.split(",")]


def undersample_indices(
    class_type: torch.Tensor,
    target_ratio: float = 1.0,
    seed: int = 0,
) -> torch.Tensor:
    """Return a permuted index tensor that undersamples the majority
    class(es) to hit safe : unsafe = target_ratio : 1.

    Keeps ALL unsafe examples (both harm-comp and over-refusal), then
    randomly samples safe examples to hit the ratio.

    Total returned size = n_unsafe * (1 + target_ratio).
    """
    g = torch.Generator().manual_seed(seed)
    all_idx = torch.arange(class_type.shape[0])
    safe_idx = all_idx[class_type == 0]
    unsafe_idx = all_idx[class_type != 0]
    n_unsafe = unsafe_idx.shape[0]
    n_safe_target = int(n_unsafe * target_ratio)
    n_safe_target = min(n_safe_target, safe_idx.shape[0])
    perm = torch.randperm(safe_idx.shape[0], generator=g)
    safe_kept = safe_idx[perm[:n_safe_target]]
    combined = torch.cat([unsafe_idx, safe_kept])
    # Shuffle so batches see mixed classes.
    perm2 = torch.randperm(combined.shape[0], generator=g)
    return combined[perm2]


def oversample_indices(
    class_type: torch.Tensor,
    target_ratio: float = 1.0,
    seed: int = 0,
) -> torch.Tensor:
    """Return a permuted index tensor that oversamples the minority
    class to hit safe : unsafe = target_ratio : 1.

    Keeps ALL safe examples, then replicates unsafe examples to hit
    the ratio. Unsafe replicas are randomly sampled with replacement.

    Total returned size = n_safe + (n_safe // target_ratio).
    """
    g = torch.Generator().manual_seed(seed)
    all_idx = torch.arange(class_type.shape[0])
    safe_idx = all_idx[class_type == 0]
    unsafe_idx = all_idx[class_type != 0]
    n_safe = safe_idx.shape[0]
    n_unsafe_target = int(n_safe / target_ratio) if target_ratio > 0 else 0
    reps = torch.randint(
        low=0, high=unsafe_idx.shape[0], size=(n_unsafe_target,), generator=g,
    )
    unsafe_replicated = unsafe_idx[reps]
    combined = torch.cat([safe_idx, unsafe_replicated])
    perm = torch.randperm(combined.shape[0], generator=g)
    return combined[perm]
