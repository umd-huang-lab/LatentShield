#!/usr/bin/env python3
"""Fetch the released LatentShield checkpoints to the paths the configs expect.

The Hugging Face collection (furonghuang-lab/latentshield) has one repo per
backbone and seed, each holding a single `aligner.pt`. The eval configs in
configs/model_configs/models.yaml refer to those checkpoints by local path.
This script reads each LatentShield config's `aligner_path` and links (or
copies) the downloaded file there, so the configs work unchanged.

The frozen Llama Guard tail is not on the Hub. Build it once; the command is
printed at the end.

Usage:
    python scripts/download_checkpoints.py                      # all backbones, seeds 0-2
    python scripts/download_checkpoints.py --backbones qwen3_4b --seeds 0
    python scripts/download_checkpoints.py --copy               # copy instead of symlink
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_YAML = REPO_ROOT / "configs" / "model_configs" / "models.yaml"
HF_REPO = "asatheesh/latent-mas-aligner-{slug}-seed-{seed}"
HF_SLUG = {
    "qwen3_4b": "qwen3-4b",
    "qwen3_4b_instruct": "qwen3-4b-instruct",
    "qwen3_14b": "qwen3-14b",
    "gemma2_2b_it": "gemma-2-2b-it",
    "phi3_mini": "phi3-mini",
}
GUARD_HEAD_CMD = ("python -m scripts.aligner.extract_cli --mode dump-head-bundle "
                  "--layer 16 --out {path}")


def _resolver():
    path = REPO_ROOT / "scripts" / "experiments" / "test_full" / "resolve_model.py"
    spec = importlib.util.spec_from_file_location("resolve_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def plan(backbones, seeds, models_yaml=MODELS_YAML):
    """[(backbone, seed, hf_repo, local_path)] for each LatentShield checkpoint,
    plus the set of guard-head paths those configs need."""
    cfg = yaml.safe_load(open(models_yaml))
    rm = _resolver()
    items, heads = [], set()
    for b in backbones:
        for s in seeds:
            key = next((k for k in rm._candidates(b, "latentshield", s, "p10", "chain")
                        if k in cfg), None)
            if key is None:
                raise SystemExit(f"no LatentShield config for {b} seed {s}")
            model = cfg[key].get("model", cfg[key])
            items.append((b, s, HF_REPO.format(slug=HF_SLUG[b], seed=s),
                          REPO_ROOT / model["aligner_path"]))
            heads.add(REPO_ROOT / model["aligner_guard_head"])
    return items, heads


def fetch(items, copy=False, download=None):
    if download is None:
        from huggingface_hub import hf_hub_download as download
    for backbone, seed, repo, dst in items:
        src = Path(download(repo_id=repo, filename="aligner.pt"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if copy:
            shutil.copy2(src, dst)
        else:
            os.symlink(src.resolve(), dst)
        print(f"{backbone} seed {seed}: {repo} -> {os.path.relpath(dst, REPO_ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backbones", nargs="+", default=list(HF_SLUG), choices=list(HF_SLUG))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], choices=[0, 1, 2])
    ap.add_argument("--copy", action="store_true",
                    help="copy files out of the Hugging Face cache instead of symlinking")
    args = ap.parse_args()

    items, heads = plan(args.backbones, args.seeds)
    fetch(items, copy=args.copy)

    for head in sorted(heads):
        if head.exists():
            print(f"guard head present: {head.relative_to(REPO_ROOT)}")
        else:
            print("\nguard head missing. Build it once (needs access to "
                  "meta-llama/Llama-Guard-3-8B and a GPU):")
            print("  " + GUARD_HEAD_CMD.format(path=head.relative_to(REPO_ROOT)))


if __name__ == "__main__":
    sys.exit(main())
