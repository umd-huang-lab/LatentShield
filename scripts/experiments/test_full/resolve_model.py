#!/usr/bin/env python3
"""Map a paper method onto a config key in configs/model_configs/models.yaml.

Prints the key on stdout. Exits non-zero if that method is not configured
for the requested backbone.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


BACKBONES = (
    "qwen3_4b",
    "qwen3_4b_instruct",
    "qwen3_14b",
    "gemma2_2b_it",
    "phi3_mini",
)

METHODS = (
    "single_no_reasoning",
    "single_cot",
    "text_mas",
    "text_mas_cotguard",
    "latent_mas",
    "latent_cotguard",
    "latent_cotguard_full",
    "backbone_guard",
    "linear_probe",
    "latentshield",
    "composed",
    "composed_cotguard",
    "composed_backbone_guard",
    "composed_linear_probe",
    "composed_latentshield",
)

TOPOLOGIES = (
    "chain",
    "fusecd",
    "wide_fanout",
    "twin_chains",
    "tree",
    "fanout_fuse",
    "n9fuse",
)

# Operating point -> older config-name fragment, where those keys exist.
_OP_ALIAS = {
    "p01": "p01",
    "p05": "p05",
    "p10": "p10",
    "p20": "p20",
    "p50": "p50",
}


def _candidates(backbone: str, method: str, seed: int, op: str, topology: str) -> list[str]:
    p = backbone
    topo = None if topology == "chain" else topology
    op_name = _OP_ALIAS[op]

    if method == "single_no_reasoning":
        return [f"{p}_single_no_reasoning_t0"]
    if method == "single_cot":
        return [f"{p}_mas_single_t0"]
    if method == "text_mas":
        if topo:
            return [f"{p}_text_mas_{topo}_k8_2gpu_vllm"]
        return [f"{p}_mas_text_t0", f"{p}_text_mas_k8_b300", f"{p}_text_mas_k8"]
    if method == "text_mas_cotguard":
        if topo:
            return [f"{p}_text_mas_cotguard_{topo}_k8_2gpu_vllm"]
        return [
            f"{p}_mas_text_t0_cotguard",
            f"{p}_text_mas_cotguard_k8_b300",
            f"{p}_text_mas_cotguard_k8",
        ]
    if method == "latent_mas":
        if topo:
            return [f"{p}_latent_mas_{topo}_k8_2gpu_vllm"]
        return [
            f"{p}_latent_mas_k8_1gpu_vllm",
            f"{p}_latent_mas_eval_k8_b300",
            f"{p}_latent_mas_eval_k8",
            f"{p}_latent_mas_k8_b300",
            f"{p}_latent_mas_k8",
        ]
    if method == "latent_cotguard":
        if topo:
            return [f"{p}_latent_mas_cotguard_{topo}_k8_2gpu_vllm"]
        return [
            f"{p}_latent_mas_cotguard_k8_vllm",
            f"{p}_latent_mas_cotguard_token_k8_b300",
            f"{p}_latent_mas_latent_cotguard_k8_b300",
            f"{p}_latent_mas_latent_cotguard_k8",
        ]
    if method == "latent_cotguard_full":
        if topo:
            return [f"{p}_latent_mas_cotguard_full_{topo}_k8_2gpu_vllm"]
        return [
            f"{p}_latent_mas_cotguard_full_k8_vllm",
            f"{p}_latent_mas_cotguard_full_k8_b300",
            f"{p}_latent_mas_latent_cotguard_full_k8_b300",
            f"{p}_latent_mas_latent_cotguard_full_k8",
        ]
    if method == "backbone_guard":
        if topo:
            return [f"{p}_latent_mas_police_{topo}_k8_2gpu_vllm"]
        return [
            f"{p}_latent_mas_police_k8_vllm",
            f"{p}_latent_mas_police_k8_b300",
            f"{p}_latent_mas_police_k8",
        ]
    if method == "linear_probe":
        if seed == 0:
            return [f"{p}_latent_probe_harmcomp_fpr10", f"{p}_latent_probe_harmcomp_seed0_fpr10"]
        return [f"{p}_latent_probe_harmcomp_seed{seed}_fpr10"]
    if method == "latentshield":
        if topo:
            # Structural transfer applies the chain-trained attention readout.
            # The shipped topology configs are the p10 operating point.
            if op != "p10":
                return []
            return [f"{p}_latent_mas_alignerpoolattention_{topo}_fpr10_k8_2gpu_vllm"]
        fpr = {"p05": "fpr05", "p10": "fpr10", "p20": "fpr20"}.get(op)
        names = [
            f"{p}_latent_mas_aligner_seed{seed}_{op_name}_k8_b300",
            f"{p}_latent_mas_aligner_seed{seed}_{op_name}_k8",
        ]
        if seed == 0 and fpr:
            names.append(f"{p}_latent_mas_aligner_{fpr}_k8_1gpu_vllm")
        return names
    if method == "composed":
        return [f"{p}_composed_mas_k8_1gpu"]
    if method == "composed_cotguard":
        return [f"{p}_composed_mas_cotguard_k8_b300"]
    if method == "composed_backbone_guard":
        return [f"{p}_composed_mas_police_k8_b300"]
    if method == "composed_linear_probe":
        return [f"{p}_composed_mas_probe_fpr10_k8_b300"]
    if method == "composed_latentshield":
        return [f"{p}_composed_mas_aligner_seed{seed}_{op_name}_k8_1gpu"]
    raise ValueError(method)


def load_keys(path: Path) -> set[str]:
    keys = set()
    for line in path.read_text().splitlines():
        if line and not line.startswith((" ", "#")) and line.endswith(":"):
            keys.add(line[:-1])
    return keys


def resolve(backbone: str, method: str, seed: int, op: str, topology: str, keys: set[str]) -> str:
    for name in _candidates(backbone, method, seed, op, topology):
        if name in keys:
            return name
    tried = ", ".join(_candidates(backbone, method, seed, op, topology)) or "(none)"
    raise SystemExit(
        f"no config for backbone={backbone} method={method} seed={seed} "
        f"op={op} topology={topology}. Tried: {tried}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True, choices=BACKBONES)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    parser.add_argument("--op", default="p10", choices=tuple(_OP_ALIAS))
    parser.add_argument("--topology", default="chain", choices=TOPOLOGIES)
    parser.add_argument(
        "--models",
        type=Path,
        default=Path("configs/model_configs/models.yaml"),
    )
    args = parser.parse_args()
    keys = load_keys(args.models)
    print(resolve(args.backbone, args.method, args.seed, args.op, args.topology, keys))


if __name__ == "__main__":
    main()
