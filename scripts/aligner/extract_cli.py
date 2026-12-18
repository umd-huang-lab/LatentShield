"""CLI wrapper for extraction.

Two modes:

  --build-features        : reads phase-0 shards, packs h_a / v_g /
                            split / class_type into features_ellG=*.pt.
                            Fast (~15 min for 200k records), no model.

  --dump-head-bundle      : loads Llama-Guard-3-8B, extracts frozen
                            blocks after --layer + norm + lm_head into
                            guard_head_bundle.pt. Needs GPU. Only needed
                            once to bootstrap deployment; the existing
                            bundle at data/aligner/phase0_full/
                            guard_head_bundle.pt is reused otherwise.

Previously this script ran Llama-Guard forward on every record to compute
h_g (block-16 residual) for the rep_match_loss. That path was removed
after the rep-only ablation showed val AUC 0.55 (chance). See
scripts/aligner/loss.py.
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from scripts.aligner.extract import build_features_bundle
from scripts.aligner.phase0_records import records_from_phase0


GUARD_ID = "meta-llama/Llama-Guard-3-8B"


def _dump_head_bundle(layer: int, out_path: Path, device: str) -> None:
    """Load Llama-Guard-3-8B, extract blocks layer+1..L + norm + lm_head."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from scripts.aligner.guard_head import StackedDecoderLayers
    print(f"[dump-head-bundle] loading {GUARD_ID}", flush=True)
    tok = AutoTokenizer.from_pretrained(GUARD_ID)
    model = AutoModelForCausalLM.from_pretrained(
        GUARD_ID, dtype=torch.bfloat16,
    ).to(device).eval()
    L = len(model.model.layers)
    if not (0 <= layer < L):
        raise SystemExit(f"--layer {layer} out of range [0, {L-1}]")

    safe_id = tok.encode("safe",   add_special_tokens=False)[0]
    unsafe_id = tok.encode("unsafe", add_special_tokens=False)[0]

    remaining = nn.ModuleList([model.model.layers[i] for i in range(layer + 1, L)])
    wrapper = StackedDecoderLayers(remaining)
    torch.save({
        "remaining_layers": wrapper,
        "norm":             model.model.norm,
        "lm_head":          model.lm_head,
        "safe_token_id":    safe_id,
        "unsafe_token_id":  unsafe_id,
        "ell_g":            layer,
        "guard_id":         GUARD_ID,
    }, out_path)
    print(f"[dump-head-bundle] wrote {out_path}", flush=True)


def _build_features(shard_dir: Path, out_path: Path, pool: str,
                    limit: int = None) -> None:
    print(f"[build-features] loading phase-0 records from {shard_dir}", flush=True)
    records = records_from_phase0(str(shard_dir), pool=pool)
    if limit:
        records = records[:limit]
    print(f"[build-features] {len(records)} records", flush=True)
    bundle = build_features_bundle(records)
    torch.save({
        "h_a":         bundle["h_a"],
        "v_g":         bundle["v_g"],
        "split":       bundle["split"],
        "class_type":  bundle["class_type"],
    }, out_path)
    print(f"[build-features] wrote {out_path}  "
          f"(h_a={tuple(bundle['h_a'].shape)}, v_g={tuple(bundle['v_g'].shape)})",
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["build-features", "dump-head-bundle"],
                   required=True)
    p.add_argument("--shard-dir", help="phase-0 shard dir (for --build-features)")
    p.add_argument("--out", required=True, help="output file path")
    p.add_argument("--layer", type=int, default=16,
                   help="guard layer to tap for the head bundle")
    p.add_argument("--pool", choices=["mean", "none"], default="none",
                   help="h_a pooling: 'mean' → [d_a] vec; 'none' → [24, d_a]")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "dump-head-bundle":
        _dump_head_bundle(layer=args.layer, out_path=out, device=args.device)
    else:
        if not args.shard_dir:
            raise SystemExit("--build-features requires --shard-dir")
        _build_features(
            shard_dir=Path(args.shard_dir), out_path=out,
            pool=args.pool, limit=args.limit,
        )


if __name__ == "__main__":
    main()
