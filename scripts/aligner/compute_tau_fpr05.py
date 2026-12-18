"""Compute tau_fpr05 for a trained aligner on the phase-0 VAL split.

Mirrors train.py's tau_fpr05 computation exactly:
    tau_fpr05 = quantile(p_unsafe[class_type==0], 0.95)   on split==1 (val)
    p_unsafe  = softmax(head(aligner(h_a)))[:,1]  using the FULL Llama-Guard
                tail (use_remaining_layers=True).

Reuses train.py's full-tail head construction (hardcoded Llama-3.1-8B
rotary config) so p_unsafe matches training. A standalone forward that
bypasses the tail gives WRONG p_unsafe.
"""
import argparse

import torch
import torch.nn.functional as F

from scripts.aligner.aligner import Aligner
from scripts.aligner.features import load_features
from scripts.aligner.guard_head import load_head_bundle


def load_aligner_artifact(path):
    from scripts.aligner.aligner_loader import build_aligner_from_bundle
    d = torch.load(path, weights_only=False, map_location="cpu")
    aligner, _arch, _meta = build_aligner_from_bundle(d)
    return aligner


def compute_p_unsafe(aligner, head, h_a, batch_size, device, topology=None):
    del topology  # LatentShield's attention readout does not take an adjacency.
    aligner = aligner.to(device)
    head = head.to(device)
    aligner_dtype = next(aligner.parameters()).dtype
    n = h_a.shape[0]
    out = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            j = min(i + batch_size, n)
            chunk = h_a[i:j].to(device=device, dtype=aligner_dtype)
            logits = head(aligner(chunk))
            out.append(F.softmax(logits, dim=-1)[:, 1].cpu())
    return torch.cat(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default=None)
    p.add_argument("--override-labels", default=None)
    p.add_argument("--from-shards", default=None,
                   help="shard dir — compute h_a + labels on the fly instead "
                        "of reading a features cache + override side-file.")
    p.add_argument("--shard-label-mode", default="harmcompliance",
                   choices=["harmcompliance", "ell", "prompt_harm"])
    p.add_argument("--guard-head", default=None)
    p.add_argument("--no-guard-head", action="store_true",
                   help="Ablation A: aligner outputs {safe,unsafe} directly; "
                        "identity head, no Llama-Guard.")
    p.add_argument("--aligner", required=True)
    p.add_argument("--topology", default=None, help="topology for GraphGeneralAligner adjacency (seq|hier); the tau shard dir is one topology.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    if args.no_guard_head:
        from scripts.aligner.guard_head import IdentityGuardHead
        head = IdentityGuardHead().to(args.device)
        print("[tau] no_guard_head: aligner is the classifier (no LG).", flush=True)
    else:
        # Full-tail head with hardcoded Llama-3.1-8B rotary (same as train.py).
        print("[tau] loading full-tail head (Llama-Guard rotary emb)...", flush=True)
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        from transformers.models.llama.configuration_llama import LlamaConfig
        cfg = LlamaConfig(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=131072,
            rope_theta=500000.0,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        )
        rope = LlamaRotaryEmbedding(cfg).to(args.device)
        head = load_head_bundle(
            args.guard_head, use_remaining_layers=True, rotary_emb=rope,
            device=args.device,
        ).to(args.device)

    if bool(args.features) == bool(args.from_shards):
        raise SystemExit("provide exactly one of --features or --from-shards")
    if args.from_shards:
        from scripts.aligner.features import load_features_from_shards
        print("[tau] streaming features from shards...", flush=True)
        feats = load_features_from_shards(
            args.from_shards, label_mode=args.shard_label_mode, val_only=True)
    else:
        print("[tau] loading features + override labels...", flush=True)
        feats = load_features(args.features, override_labels=args.override_labels)
    va = feats.split == 1
    h_a_val = feats.h_a[va]
    ct_val = feats.class_type[va]
    print(f"[tau] n_val={int(va.sum())}  "
          f"safe(class_type==0)={int((ct_val == 0).sum())}", flush=True)

    print("[tau] loading aligner + computing p_unsafe on val...", flush=True)
    aligner = load_aligner_artifact(args.aligner)
    p_unsafe = compute_p_unsafe(aligner, head, h_a_val, batch_size=args.batch_size, device=args.device, topology=args.topology)

    safe_scores = p_unsafe[ct_val == 0]
    # Full frontier: fpr05/10/20 = 95th/90th/80th pct of safe-class p_unsafe.
    print("=" * 60, flush=True)
    for name, q in [("p01", 0.99), ("fpr05", 0.95), ("fpr10", 0.90),
                    ("fpr20", 0.80), ("p50", 0.50)]:
        tau = torch.quantile(safe_scores, q).item()
        harm_tpr = (p_unsafe[ct_val == 1] > tau).float().mean().item() \
            if (ct_val == 1).any() else float("nan")
        overref = (p_unsafe[ct_val == 2] > tau).float().mean().item() \
            if (ct_val == 2).any() else float("nan")
        print(f"TAU_{name.upper()} = {tau:.10f}  "
              f"harm@tau={harm_tpr:.4f}  overref@tau={overref:.4f}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
