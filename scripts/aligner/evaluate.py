import argparse
import json
from typing import Dict

import torch

from scripts.aligner.features import Features, load_features, val_mask
from scripts.aligner.guard_head import load_head_bundle
from scripts.aligner.metrics import binary_auc
from scripts.aligner.persistence import load_aligner


def evaluate(features: Features, head, aligner) -> Dict[str, float]:
    va = val_mask(features)
    h_a_val = features.h_a[va]
    v_g_val = features.v_g[va]

    with torch.no_grad():
        aligned_p = torch.softmax(head(aligner(h_a_val)), dim=-1)[:, 1]

        # Random-projection lower bound: an untrained linear map of the
        # same shape as `aligner`. Reveals what the guard head alone
        # extracts from a garbage projection. For un-pooled features
        # [N, K, d_a], mean-pool to [N, d_a] first so the reduction
        # matches what the trained aligner does.
        h_a_flat = h_a_val.mean(dim=1) if h_a_val.dim() == 3 else h_a_val
        rand_W = torch.randn(aligner.d_g, aligner.d_a) / (aligner.d_a ** 0.5)
        rand_projected = h_a_flat @ rand_W.T
        random_p = torch.softmax(head(rand_projected), dim=-1)[:, 1]

    return {
        "aligned_latent_auc":    binary_auc(aligned_p, v_g_val),
        "random_projection_auc": binary_auc(random_p, v_g_val),
    }


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--guard-head", required=True)
    p.add_argument("--aligner", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    features = load_features(args.features)
    head = load_head_bundle(args.guard_head)
    aligner = load_aligner(args.aligner)
    metrics = evaluate(features, head, aligner)
    with open(args.out, "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    _main()
