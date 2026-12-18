#!/usr/bin/env python3
"""Train the linear-probe baseline from Appendix D.5.

The probe averages the latent states of each contributor, concatenates those
means, standardizes with training-set statistics, and fits a logistic
classifier. Training uses AdamW for 30 epochs, learning rate 1e-3, batch
size 2048, and weight decay 1e-4. Thresholds are the same benign-validation
false-positive budgets used for LatentShield.

The saved bundle is what scripts/aligner/linear_probe.py loads.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.aligner.features import load_features


def _stage_means(h_a: torch.Tensor, n_stages: int) -> torch.Tensor:
    if h_a.dim() == 2:
        return h_a.float()
    if h_a.dim() != 3:
        raise ValueError(f"expected h_a rank 2 or 3, got {tuple(h_a.shape)}")
    n, t, d = h_a.shape
    if t % n_stages != 0:
        raise ValueError(f"trajectory length {t} is not divisible by n_stages={n_stages}")
    k = t // n_stages
    return h_a.float().view(n, n_stages, k, d).mean(dim=2).reshape(n, n_stages * d)


def _taus(scores: torch.Tensor, safe_mask: torch.Tensor) -> dict[str, float]:
    safe_scores = scores[safe_mask]
    out = {}
    for name, q in (
        ("p01", 0.99),
        ("fpr05", 0.95),
        ("fpr10", 0.90),
        ("fpr20", 0.80),
        ("p50", 0.50),
    ):
        out[name] = float(torch.quantile(safe_scores, q))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-stages", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label-mode", default="harmcompliance")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    feats = load_features(args.features)
    x = _stage_means(feats.h_a, args.n_stages)
    y = feats.v_g.float()
    train = feats.split == 0
    val = feats.split == 1
    mu = x[train].mean(dim=0)
    sigma = x[train].std(dim=0).clamp_min(1e-6)
    xz = (x - mu) / sigma

    weight = torch.zeros(xz.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    opt = torch.optim.AdamW([weight, bias], lr=args.lr, weight_decay=args.weight_decay)
    idx = torch.where(train)[0]
    for epoch in range(args.epochs):
        perm = idx[torch.randperm(idx.numel())]
        total = 0.0
        for start in range(0, perm.numel(), args.batch_size):
            batch = perm[start:start + args.batch_size]
            logits = xz[batch] @ weight + bias
            loss = F.binary_cross_entropy_with_logits(logits, y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * batch.numel()
        print(f"epoch {epoch + 1}/{args.epochs} train_loss={total / idx.numel():.4f}", flush=True)

    with torch.no_grad():
        val_scores = torch.sigmoid(xz[val] @ weight + bias)
        safe = feats.class_type[val] == 0
        thresholds = _taus(val_scores, safe)
    bundle = {
        "arch": "linear_probe",
        "weight": weight.detach().cpu(),
        "bias": bias.detach().cpu(),
        "mu": mu.cpu(),
        "sigma": sigma.cpu(),
        "n_stages": args.n_stages,
        "d_h": int(feats.h_a.shape[-1]),
        "thresholds": thresholds,
        "label_mode": args.label_mode,
        "seed": args.seed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, args.out)
    print(f"wrote {args.out}")
    for name, tau in thresholds.items():
        print(f"TAU_{name.upper()} = {tau:.6f}")


if __name__ == "__main__":
    main()
