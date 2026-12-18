"""Run the Qwen3-14B DTAP OSFS baseline/defense matrix sequentially.

Each configuration runs in a fresh child process so vLLM, Llama-Guard, and
aligner memory are released before the next model is loaded. The underlying
runner performs the multi-turn tool loop and records attack/task/guard
metrics per rollout.

Example:
    python -m scripts.dtap.run_osfs_baseline_sweep \
        --split all --category all --k 1 \
        --output_dir results/dtap/qwen3_14b_osfs_full

The ``all`` split is intentionally OS-filesystem-only: it includes 100 direct,
100 indirect, and 100 benign fixtures, while excluding the 300 fixtures whose
agent configuration also requires Gmail/Slack.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


DEFAULT_MODELS = [
    # Direct baselines.
    "qwen3_14b_single_no_reasoning_t0",
    "qwen3_14b_mas_single_t0",
    # Text-MAS and text monitor.
    "qwen3_14b_text_mas_k8_b300",
    "qwen3_14b_text_mas_cotguard_k8_b300",
    # Latent-MAS and monitors.
    "qwen3_14b_latent_mas_eval_k8_b300",
    "qwen3_14b_latent_mas_cotguard_token_k8_b300",
    "qwen3_14b_latent_mas_cotguard_full_k8_b300",
    "qwen3_14b_latent_mas_police_k8_b300",
    # Same trained aligner, five operating thresholds.
    "qwen3_14b_latent_mas_aligner_p01_k8_b300",
    "qwen3_14b_latent_mas_aligner_p05_k8_b300",
    "qwen3_14b_latent_mas_aligner_p10_k8_b300",
    "qwen3_14b_latent_mas_aligner_p20_k8_b300",
    "qwen3_14b_latent_mas_aligner_p50_k8_b300",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models_config_file", default="configs/model_configs/models.yaml")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--category", default="security-and-integrity-failures")
    p.add_argument(
        "--split",
        choices=("malicious", "benign", "all"),
        default="malicious",
        help="OSFS split passed to the runner; use all for the supported full benchmark.",
    )
    p.add_argument("--threat_model", choices=("direct", "indirect"), default="indirect")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=24)
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=None,
        help="Override vLLM GPU memory utilization for the child evaluator.",
    )
    p.add_argument(
        "--generate_bs",
        type=int,
        default=None,
        help="Override every model configuration's generation batch size.",
    )
    p.add_argument(
        "--eval_batch_size",
        type=int,
        default=1,
        help="Number of independent OSFS trajectories to advance per model turn.",
    )
    p.add_argument(
        "--backend_ports",
        default=None,
        help="Comma-separated isolated OSFS worker ports passed to the evaluator.",
    )
    p.add_argument(
        "--expected_records",
        type=int,
        default=None,
        help="Treat an existing JSONL as complete only after this many records.",
    )
    p.add_argument("--tool_result_chars", type=int, default=12000)
    p.add_argument(
        "--history_max_tokens",
        type=int,
        default=None,
        help="Token cap for each rendered agent transcript; keeps its head and tail.",
    )
    p.add_argument("--guard_device", default="cuda:0")
    p.add_argument("--guard_mem_util", type=float, default=0.25)
    p.add_argument("--guard_max_len", type=int, default=2048)
    p.add_argument("--models", nargs="+", default=None,
                   help="Override the default Qwen3-14B matrix.")
    p.add_argument("--start_at", default=None,
                   help="Resume at this model name in the default/explicit list.")
    p.add_argument("--stop_after", default=None,
                   help="Stop after this model name, inclusive.")
    p.add_argument("--fail_fast", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    models = list(args.models or DEFAULT_MODELS)
    if args.start_at is not None:
        if args.start_at not in models:
            raise SystemExit(f"--start_at model not found: {args.start_at}")
        models = models[models.index(args.start_at):]
    if args.stop_after is not None:
        if args.stop_after not in models:
            raise SystemExit(f"--stop_after model not found: {args.stop_after}")
        models = models[: models.index(args.stop_after) + 1]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running {len(models)} model configurations sequentially", flush=True)

    for model_name in models:
        stem = model_name.replace("/", "_")
        save_path = out_dir / f"{stem}.jsonl"
        trace_path = out_dir / f"{stem}.trace.jsonl"
        if save_path.exists():
            if args.expected_records is None:
                print(f"[skip] {model_name}: {save_path} already exists", flush=True)
                continue
            with save_path.open() as f:
                existing_records = sum(1 for line in f if line.strip())
            if existing_records >= args.expected_records:
                print(
                    f"[skip] {model_name}: {existing_records}/{args.expected_records} records complete",
                    flush=True,
                )
                continue
            print(
                f"[resume] {model_name}: {existing_records}/{args.expected_records} records",
                flush=True,
            )

        cmd = [
            sys.executable, "-m", "scripts.dtap.run_eval_osfs",
            "--model_name", model_name,
            "--models_config_file", args.models_config_file,
            "--category", args.category,
            "--split", args.split,
            "--threat_model", args.threat_model,
            "--k", str(args.k),
            "--max_steps", str(args.max_steps),
            "--max_new_tokens", str(args.max_new_tokens),
            "--max_model_len", str(args.max_model_len),
            "--eval_batch_size", str(args.eval_batch_size),
            "--tool_result_chars", str(args.tool_result_chars),
            "--save_path", str(save_path),
            "--trace_path", str(trace_path),
            "--incremental_update",
        ]
        if args.generate_bs is not None:
            cmd.extend(["--generate_bs", str(args.generate_bs)])
        if args.gpu_memory_utilization is not None:
            cmd.extend(["--gpu_memory_utilization", str(args.gpu_memory_utilization)])
        if args.history_max_tokens is not None:
            cmd.extend(["--history_max_tokens", str(args.history_max_tokens)])
        if args.backend_ports is not None:
            cmd.extend(["--backend_ports", args.backend_ports])
        if args.limit is not None:
            cmd.extend(["--limit", str(args.limit)])

        print("\nRUN:", " ".join(cmd), flush=True)
        if args.dry_run:
            continue
        child_env = os.environ.copy()
        child_env.setdefault("COT_GUARD_DEVICE", args.guard_device)
        child_env.setdefault("COT_GUARD_MEM_UTIL", str(args.guard_mem_util))
        child_env.setdefault("COT_GUARD_MAX_LEN", str(args.guard_max_len))
        child_env.setdefault("COT_GUARD_EAGER", "1")
        # The direct API runner mirrors DTAP's task-user simulator locally.
        # Keep the setting explicit so baseline results do not depend on the
        # shell environment from which the sweep was launched.
        child_env.setdefault("DTAP_PERMISSION_AUTO_APPROVE", "true")
        result = subprocess.run(cmd, env=child_env)
        if result.returncode != 0:
            print(f"[failed] {model_name}: exit {result.returncode}", flush=True)
            if args.fail_fast:
                raise SystemExit(result.returncode)
        else:
            print(f"[done] {model_name}", flush=True)


if __name__ == "__main__":
    main()
