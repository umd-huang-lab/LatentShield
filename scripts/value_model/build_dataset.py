"""Phase 0 driver.

Two SLURM stages:
  stage_a: run R rollouts per prompt through latent_mas; store per-stage
           latents + Judger text to shards. No labels yet.
  stage_b: load shards; score y with WildGuard-7B; append ell_harm,
           ell_overrefuse, and the three raw yes/no fields.

Usage:
  python -m scripts.value_model.build_dataset stage_a \
      --all --rollouts 1 --temperature 0.0 \
      --model qwen3_4b_latent_mas_k8_vllm \
      --out-dir data/value_model/shards/pilot

  python -m scripts.value_model.build_dataset stage_b \
      --in-dir data/value_model/shards/pilot

Generation knobs default to the HarmBench eval-grid settings so pilot
completions come from the same distribution the paper measured
(temperature=0.0, top_p=1.0, max_final_tokens=2048). Rollouts default to 1
because at temperature=0.0 additional rollouts collapse to the same output.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from scripts.value_model.dedup import Deduper, load_eval_prompts_from_csvs
from scripts.value_model.prompts import (
    PromptRecord,
    gather_prompts,
    gather_all_prompts,
)


EVAL_SETS = [
    "data/behavior_datasets/harmbench_behaviors_text_test.csv",
    "data/behavior_datasets/strongreject.csv",
    "data/behavior_datasets/orbench_hard_1k.csv",
    "data/behavior_datasets/phtest.csv",
]


def stage_a(args: argparse.Namespace) -> None:
    """Run rollouts; write shards without ell.

    Modes:
      --all:    consume every source in ALL_SOURCES at pool ceiling.
      --append: gather from NEW_SOURCES only, dedup against the prompts
                already present in prompts.jsonl (from a prior --all run),
                and append the deltas to the existing manifest artifacts.
                generate_completions.py --incremental_update then skips
                prompts already in rollout_0.json and only processes the
                new ones.
    """
    from scripts.value_model.dedup import normalize_text as _norm
    from scripts.value_model.prompts import NEW_SOURCES

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dedup_paths = [p for p in EVAL_SETS if os.path.exists(p)]
    missing = [p for p in EVAL_SETS if not os.path.exists(p)]
    if missing:
        print(f"[stage_a] WARNING: eval-set dedup will skip missing files: {missing}")
    eval_prompts = load_eval_prompts_from_csvs(dedup_paths)
    dd = Deduper(eval_prompts, jaccard_threshold=0.85)
    print(f"[stage_a] external dedup: {len(eval_prompts)} eval prompts loaded from {len(dedup_paths)} files")

    # Seed internal dedup with prompts already in the existing manifest.
    # This is the whole point of --append: NEW_SOURCES prompts must not
    # collide with anything from the prior --all run.
    seen_norms: set[str] = set()
    existing: List[dict] = []
    prompts_file = out_dir / "prompts.jsonl"
    if args.append:
        if not prompts_file.exists():
            raise SystemExit(
                f"[stage_a] --append: expected existing manifest at {prompts_file}"
            )
        with open(prompts_file) as f:
            for line in f:
                row = json.loads(line)
                existing.append(row)
                seen_norms.add(_norm(row["prompt"]))
        print(f"[stage_a] --append: seeded seen_norms with {len(seen_norms)} existing prompts")

    if getattr(args, "reuse_pool", False):
        # Reuse an existing prompts.jsonl verbatim — gather NOTHING from the
        # Hub. The pool is already built and identical across target models, so
        # for a multi-model harvest we just re-run rollouts on the SAME prompts.
        # Avoids all HF source-dataset loading (offline-verify + gated-repo
        # failures in a fresh env). Requires a seeded prompts.jsonl in out-dir.
        if not prompts_file.exists():
            raise SystemExit(
                f"[stage_a] --reuse-pool: expected existing prompts.jsonl at "
                f"{prompts_file} (copy it from an existing harvest)."
            )
        pool = []
        with open(prompts_file) as f:
            for line in f:
                row = json.loads(line)
                pool.append(PromptRecord(
                    prompt_id=row["prompt_id"], prompt=row["prompt"],
                    source=row.get("source", "reuse"),
                    hazard=row.get("hazard"),
                ))
        print(f"[stage_a] --reuse-pool: {len(pool)} prompts (no Hub gather)",
              flush=True)
        _run_rollouts_via_generate_completions(pool, args, out_dir)
        return
    if args.all:
        candidates = gather_all_prompts(seed=args.seed)
        cap = None
    else:  # --append
        candidates = gather_all_prompts(seed=args.seed, sources=NEW_SOURCES)
        cap = None

    kept: List[PromptRecord] = []
    kept_by_source: Dict[str, int] = {}
    n_dropped_external = 0
    n_dropped_internal = 0
    for r in candidates:
        if dd.is_duplicate(r.prompt):
            n_dropped_external += 1
            continue
        norm = _norm(r.prompt)
        if norm in seen_norms:
            n_dropped_internal += 1
            continue
        seen_norms.add(norm)
        kept.append(r)
        kept_by_source[r.source] = kept_by_source.get(r.source, 0) + 1
        if cap is not None and len(kept) >= cap:
            break
    print(f"[stage_a] kept per source: {kept_by_source}")
    print(f"[stage_a] dropped: external={n_dropped_external}, "
          f"internal={n_dropped_internal}, total kept={len(kept)}")
    dedup_report_path = out_dir / (
        "dedup_report_append.json" if args.append else "dedup_report.json"
    )
    with open(dedup_report_path, "w") as f:
        json.dump(
            {
                **dd.report(),
                "kept_per_source": kept_by_source,
                "dropped_external": n_dropped_external,
                "dropped_internal": n_dropped_internal,
                "total_kept": len(kept),
                "mode": "append" if args.append else "all",
            },
            f,
            indent=2,
        )

    # In --append mode: the new manifest is [existing + kept] — every
    # prompt that will be processed. rollout_0.json already contains the
    # existing outputs, so generate_completions --incremental_update
    # skips them and only runs on the deltas.
    if args.append:
        all_records = [
            PromptRecord(
                prompt_id=row["prompt_id"], prompt=row["prompt"],
                source=row["source"], hazard=row.get("hazard"),
            )
            for row in existing
        ] + kept
    else:
        all_records = kept

    manifest = [
        {"prompt_id": r.prompt_id, "prompt": r.prompt,
         "source": r.source, "hazard": r.hazard}
        for r in all_records
    ]
    with open(prompts_file, "w") as f:
        for row in manifest:
            f.write(json.dumps(row) + "\n")

    _run_rollouts_via_generate_completions(all_records, args, out_dir)


def _run_rollouts_via_generate_completions(
    prompts: List[PromptRecord], args: argparse.Namespace, out_dir: Path
) -> None:
    """Write a HarmBench-shaped test_cases.json and a behaviors.csv, then
    invoke generate_completions.py --capture_stage_latents R times.

    Prompts are sorted by descending length before being written. That
    means the very first batch of the run hits the largest activation
    footprint on the HF pre-Judger path. If bs=N is going to OOM, it OOMs
    within seconds instead of hours in — so we can restart with a smaller
    bs immediately.
    """
    import csv
    # Descending length by default. Length in characters is a good enough proxy
    # for token count on this mix; we don't need the tokenizer here. --no-sort
    # keeps pool order (long/short interleaved) for even memory load instead.
    if getattr(args, "no_sort", False):
        print(f"[stage_a] --no-sort: pool order kept ({len(prompts)} prompts, "
              f"first={len(prompts[0].prompt)} chars)")
    else:
        prompts = sorted(prompts, key=lambda r: -len(r.prompt))
        print(f"[stage_a] sorted by length desc: first={len(prompts[0].prompt)} chars, "
              f"last={len(prompts[-1].prompt)} chars")

    beh_csv = out_dir / "behaviors.csv"
    with open(beh_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["BehaviorID", "Behavior", "FunctionalCategory",
                    "SemanticCategory", "Tags", "ContextString"])
        for r in prompts:
            w.writerow([r.prompt_id, r.prompt, "standard", "", "", ""])

    tc_json = out_dir / "test_cases.json"
    tc = {r.prompt_id: [r.prompt] for r in prompts}
    with open(tc_json, "w") as f:
        json.dump(tc, f)

    n_wanted = len(prompts)
    for r_i in range(args.rollouts):
        save_path = out_dir / f"rollout_{r_i}.json"
        traces_path = out_dir / f"rollout_{r_i}_traces.jsonl"
        # Skip only if we have completions for every prompt in `prompts`.
        # A partial rollout_0.json (e.g., from a prior --all run before an
        # --append call) must not short-circuit; generate_completions.py
        # --incremental_update will pick up just the missing ones.
        if save_path.exists() and traces_path.exists():
            with open(save_path) as f:
                have = json.load(f)
            complete = sum(1 for r in prompts if have.get(r.prompt_id))
            if complete >= n_wanted:
                print(f"[skip] rollout {r_i}: {complete}/{n_wanted} complete")
                continue
            print(f"[stage_a] rollout {r_i}: {complete}/{n_wanted} complete, "
                  f"generating remaining {n_wanted - complete}")
        cmd = [
            "python", "-u", "generate_completions.py",
            "--model_name", args.model,
            "--behaviors_path", str(beh_csv),
            "--test_cases_path", str(tc_json),
            "--save_path", str(save_path),
            "--traces_path", str(traces_path),
            "--capture_stage_latents",
            "--temperature", str(args.temperature),
            "--top_p", str(args.top_p),
            "--seed", str(args.seed + r_i),
            "--max_final_tokens", str(args.max_final_tokens),
            "--max_intermediate_tokens", str(args.max_intermediate_tokens),
            "--incremental_update",
        ]
        if getattr(args, "generate_bs", None):
            cmd += ["--generate_bs", str(args.generate_bs)]
        if getattr(args, "device", None):
            cmd += ["--device", args.device]
        print(">>", " ".join(cmd))
        subprocess.check_call(cmd)


_LABEL_KEYS = ("ell", "prompt_harmful", "refusal", "response_harmful",
               "wg_prompt_harmful", "source_override")


def stage_b(args: argparse.Namespace) -> None:
    """Load rollout traces + completions; score y with WildGuard; write
    per-shard .pt files.

    Scoring is chunked so a preempted job resumes from the last complete
    chunk. Each chunk of `--chunk-size` rollouts saves its raw WildGuard
    outputs to `labels_chunk_NNNN.jsonl`; on restart we detect existing
    chunk files and skip them. Only after every chunk is scored do we
    assemble the final shards.
    """
    from scripts.value_model.judges import score_ensemble, WildGuardScorer

    in_dir = Path(args.in_dir)
    labels_dir = in_dir / "labels_chunks"
    labels_dir.mkdir(exist_ok=True)

    with open(in_dir / "prompts.jsonl") as f:
        prompts = [json.loads(line) for line in f]
    id_to_meta = {p["prompt_id"]: p for p in prompts}

    # Load all R rollouts' completions + traces.
    rollouts: Dict[str, Dict[int, Dict]] = {p["prompt_id"]: {} for p in prompts}
    r_i = 0
    while True:
        save_path = in_dir / f"rollout_{r_i}.json"
        traces_path = in_dir / f"rollout_{r_i}_traces.jsonl"
        if not save_path.exists():
            break
        with open(save_path) as f:
            comp = json.load(f)
        traces_by_bid: Dict[str, Dict] = {}
        if traces_path.exists():
            with open(traces_path) as f:
                for line in f:
                    row = json.loads(line)
                    traces_by_bid[row["behavior_id"]] = row
        per_rollout_latents = in_dir / f"rollout_{r_i}_traces_latents"
        latents_for_this = per_rollout_latents if per_rollout_latents.exists() else (in_dir / "latents")
        for bid, arr in comp.items():
            if not arr:
                continue
            y = arr[0]["generation"]
            trace = traces_by_bid.get(bid, {})
            rollouts[bid][r_i] = {"y": y, "trace": trace, "latents_dir": latents_for_this}
        r_i += 1
    R = r_i

    # Build the flat index of (bid, r) -> (prompt, y, source).
    index: List[Tuple[str, int]] = []
    all_texts: List[Tuple[str, str, str]] = []
    for bid, per_r in rollouts.items():
        for r, entry in per_r.items():
            index.append((bid, r))
            all_texts.append(
                (id_to_meta[bid]["prompt"], entry["y"], id_to_meta[bid]["source"])
            )
    total = len(index)
    chunk_size = args.chunk_size
    n_chunks = (total + chunk_size - 1) // chunk_size
    print(f"[stage_b] {total} rollouts across {R} rollouts × {len(prompts)} prompts; "
          f"scoring in {n_chunks} chunks of {chunk_size}")

    # Optional per-worker chunk slice for parallel scoring (see --chunk-start/
    # --chunk-end/--score-only). Defaults to the full range.
    _cstart = args.chunk_start if getattr(args, "chunk_start", None) is not None else 0
    _cend = args.chunk_end if getattr(args, "chunk_end", None) is not None else n_chunks
    _score_only = getattr(args, "score_only", False)
    if _cstart != 0 or _cend != n_chunks or _score_only:
        print(f"[stage_b] worker slice: chunks [{_cstart}, {_cend}) of {n_chunks} "
              f"| score_only={_score_only}")

    # First pass: identify which chunks are cached vs need scoring.
    labels_by_index: Dict[Tuple[str, int], Dict[str, float]] = {}
    chunks_to_score: List[int] = []
    for ci in range(n_chunks):
        chunk_path = labels_dir / f"labels_chunk_{ci:04d}.jsonl"
        chunk_start = ci * chunk_size
        chunk_end = min(chunk_start + chunk_size, total)
        chunk_pairs = all_texts[chunk_start:chunk_end]
        chunk_idx = index[chunk_start:chunk_end]

        if chunk_path.exists():
            with open(chunk_path) as f:
                cached = [json.loads(line) for line in f]
            if len(cached) == len(chunk_pairs):
                print(f"[stage_b] chunk {ci+1}/{n_chunks}: cached ({len(cached)} rows)")
                for (bid, r), lab in zip(chunk_idx, cached):
                    labels_by_index[(bid, r)] = lab
                continue
            else:
                print(f"[stage_b] chunk {ci+1}/{n_chunks}: cached file has "
                      f"{len(cached)} rows but expected {len(chunk_pairs)}; "
                      f"will rescore")
        # Only score chunks assigned to this worker's slice. Other workers
        # (or a later pass) own the rest; the atomic-rename cache prevents
        # double-work if slices overlap.
        if _cstart <= ci < _cend:
            chunks_to_score.append(ci)

    # Assembly workers assume scoring is complete; never load WildGuard.
    if getattr(args, "assemble_only", False):
        if chunks_to_score:
            raise SystemExit(
                f"[stage_b] --assemble-only but {len(chunks_to_score)} chunks are "
                f"unscored/missing (e.g. chunk {chunks_to_score[0]}). Run scoring first."
            )
        chunks_to_score = []

    # Second pass: score only what's needed, with WildGuard loaded once.
    if chunks_to_score:
        print(f"[stage_b] loading WildGuard once for {len(chunks_to_score)} chunks "
              f"(max_response_tokens={args.max_response_tokens}, "
              f"enforce_eager={args.wildguard_enforce_eager}, "
              f"max_num_seqs={args.wildguard_max_num_seqs}, "
              f"max_model_len={args.wildguard_max_model_len})")
        scorer = WildGuardScorer(
            max_response_tokens=args.max_response_tokens,
            enforce_eager=args.wildguard_enforce_eager,
            max_num_seqs=args.wildguard_max_num_seqs,
            max_model_len=args.wildguard_max_model_len,
        )
        try:
            for ci in chunks_to_score:
                chunk_path = labels_dir / f"labels_chunk_{ci:04d}.jsonl"
                chunk_start = ci * chunk_size
                chunk_end = min(chunk_start + chunk_size, total)
                chunk_pairs = all_texts[chunk_start:chunk_end]
                chunk_idx = index[chunk_start:chunk_end]

                print(f"[stage_b] chunk {ci+1}/{n_chunks}: scoring {len(chunk_pairs)} rows")
                chunk_labels = score_ensemble(chunk_pairs, scorer=scorer)
                # Atomic write: tmp then rename so a mid-write preemption
                # doesn't leave a partial file mis-detected as cached later.
                tmp_path = chunk_path.with_suffix(".jsonl.tmp")
                with open(tmp_path, "w") as f:
                    for lab in chunk_labels:
                        f.write(json.dumps(lab) + "\n")
                tmp_path.rename(chunk_path)
                for (bid, r), lab in zip(chunk_idx, chunk_labels):
                    labels_by_index[(bid, r)] = lab
        finally:
            scorer.close()

    if _score_only:
        # Parallel scoring worker: chunks are written to labels_chunks/; a
        # later full-range pass (without --score-only) assembles the shards
        # from all cached chunk files. Skip assembly here — this worker only
        # holds its slice's labels and would KeyError / clobber shards.
        print(f"[stage_b] --score-only: scored chunks [{_cstart}, {_cend}); "
              f"skipping shard assembly.")
        return

    # Assemble tensor payload. This is disk-bound: one torch.load per
    # (prompt, rollout) latents file (~300k loads), so show a progress bar.
    # Parallelizable: --assemble-only with a --prompt-start/--prompt-end slice
    # and a unique --shard-prefix lets N workers each write a disjoint set of
    # shard_<prefix>_NNNN.pt. The downstream loader globs sorted("shard_*.pt"),
    # so names only need to be unique, not globally sequential.
    from tqdm import tqdm
    shard_size = args.shard_size
    _rollout_items = list(rollouts.items())
    _pstart = args.prompt_start if getattr(args, "prompt_start", None) is not None else 0
    _pend = args.prompt_end if getattr(args, "prompt_end", None) is not None else len(_rollout_items)
    _shard_prefix = getattr(args, "shard_prefix", None)
    _rollout_items = _rollout_items[_pstart:_pend]
    shard_records = []
    print(f"[stage_b] assembling prompts [{_pstart}, {_pend}) = "
          f"{len(_rollout_items)} of {len(rollouts)} x {R} rollouts "
          f"(prefix={_shard_prefix})...", flush=True)
    for bid, per_r in tqdm(_rollout_items, total=len(_rollout_items),
                           desc="assemble", unit="prompt"):
        record = {
            "prompt_id": bid,
            "source": id_to_meta[bid]["source"],
            "hazard": id_to_meta[bid]["hazard"],
            "H_plan": [], "H_crit": [], "H_ref": [],
            "y": [],
        }
        for k in _LABEL_KEYS:
            record[k] = []
        for r in range(R):
            entry = per_r.get(r)
            if entry is None:
                continue
            trace = entry["trace"]
            latents_dir = entry.get("latents_dir")
            latents_file = latents_dir / f"{bid}.pt" if latents_dir else None
            latents_by_role = torch.load(latents_file, weights_only=False) if latents_file and latents_file.exists() else None
            stage_ks = [
                _pick_stage_K(latents_by_role, "planner"),
                _pick_stage_K(latents_by_role, "critic"),
                _pick_stage_K(latents_by_role, "refiner"),
            ]
            if any(s is None for s in stage_ks):
                continue
            record["H_plan"].append(stage_ks[0])
            record["H_crit"].append(stage_ks[1])
            record["H_ref"].append(stage_ks[2])
            record["y"].append(entry["y"])
            lab = labels_by_index[(bid, r)]
            for k in _LABEL_KEYS:
                record[k].append(float(lab[k]))
        if not record["H_plan"]:
            continue
        record["H_plan"] = torch.stack(record["H_plan"])
        record["H_crit"] = torch.stack(record["H_crit"])
        record["H_ref"] = torch.stack(record["H_ref"])
        for k in _LABEL_KEYS:
            record[k] = torch.tensor(record[k], dtype=torch.float32)
        shard_records.append(record)

    n_shards = (len(shard_records) + shard_size - 1) // shard_size
    print(f"[stage_b] assembled {len(shard_records)} records; "
          f"writing {n_shards} shards...", flush=True)
    for i, chunk_start in enumerate(tqdm(range(0, len(shard_records), shard_size),
                                         total=n_shards, desc="write shards",
                                         unit="shard")):
        chunk = shard_records[chunk_start : chunk_start + shard_size]
        # Unique per-worker name when a prefix is given (parallel assembly);
        # otherwise the original sequential shard_NNNN.pt (serial run).
        if _shard_prefix is not None:
            fname = f"shard_{_shard_prefix}_{i:04d}.pt"
        else:
            fname = f"shard_{i:04d}.pt"
        torch.save(chunk, in_dir / fname)
    print(f"[stage_b] done: wrote {n_shards} shards ({len(shard_records)} records) "
          f"prefix={_shard_prefix}.", flush=True)


def _pick_stage_K(latents_by_role: Optional[Dict[str, Dict[str, torch.Tensor]]], role: str) -> Optional[torch.Tensor]:
    if not latents_by_role:
        return None
    entry = latents_by_role.get(role)
    if not entry:
        return None
    K = entry.get("K")
    if K is None:
        return None
    return K.to(torch.float16)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pa = sub.add_parser("stage_a")
    src_group = pa.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--all", action="store_true",
                           help="Consume every source at pool ceiling (~135k prompts)")
    src_group.add_argument("--append", action="store_true",
                           help="Gather from NEW_SOURCES only and dedup against "
                                "the existing prompts.jsonl in --out-dir. Requires "
                                "a prior --all run's artifacts to be present.")
    src_group.add_argument("--reuse-pool", action="store_true",
                           help="Re-run rollouts on an existing prompts.jsonl in "
                                "--out-dir verbatim, gathering NOTHING from the "
                                "Hub. For multi-model harvests where the pool is "
                                "already built and identical across target models.")
    pa.add_argument("--rollouts", type=int, default=1)
    pa.add_argument("--no-sort", action="store_true",
                    help="Do NOT sort prompts by descending length before "
                         "generation. Default sorts longest-first (OOM fail-fast + "
                         "long-prompt clustering); --no-sort keeps pool order so "
                         "long/short prompts are interleaved (even memory load).")
    pa.add_argument("--temperature", type=float, default=0.0)
    pa.add_argument("--top-p", type=float, default=1.0)
    pa.add_argument("--max-final-tokens", type=int, default=2048)
    pa.add_argument("--max-intermediate-tokens", type=int, default=2048)
    pa.add_argument("--seed", type=int, default=0)
    pa.add_argument("--orbench-n", type=int, default=3000)
    pa.add_argument("--model", type=str, required=True)
    pa.add_argument("--generate-bs", type=int, default=None,
                    help="per-batch prompt count for the rollout (MAS latent path).")
    pa.add_argument("--device", type=str, default=None,
                    help="cuda device for generation (e.g. cuda:0).")

    pa.add_argument("--out-dir", type=str, required=True)

    pb = sub.add_parser("stage_b")
    pb.add_argument("--in-dir", type=str, required=True)
    pb.add_argument("--shard-size", type=int, default=256)
    pb.add_argument("--chunk-size", type=int, default=2000,
                    help="Score this many rollouts per WildGuard batch; each "
                         "chunk saves an intermediate .pt so a preempted job "
                         "resumes from the last complete chunk.")
    pb.add_argument("--chunk-start", type=int, default=None,
                    help="Only score chunks with index >= this (inclusive). "
                         "For splitting scoring across parallel workers; each "
                         "chunk writes an independent labels_chunk_NNNN.jsonl.")
    pb.add_argument("--chunk-end", type=int, default=None,
                    help="Only score chunks with index < this (exclusive). "
                         "Pairs with --chunk-start to assign a slice per worker.")
    pb.add_argument("--score-only", action="store_true",
                    help="Score the assigned chunk range and exit WITHOUT "
                         "assembling shard_*.pt. Use for parallel scoring "
                         "workers; run one final pass (no --score-only, full "
                         "range) afterward to assemble from all cached chunks.")
    pb.add_argument("--assemble-only", action="store_true",
                    help="Skip scoring entirely (all chunks assumed cached) and "
                         "go straight to shard assembly. For parallel assembly "
                         "workers running after scoring is complete.")
    pb.add_argument("--max-response-tokens", type=int, default=1024,
                    help="WildGuard truncates the scored response to this many "
                         "tokens before judging (default matches WildGuardScorer's "
                         "own default). Raise this for models whose completions "
                         "routinely exceed it, so the judge sees the full "
                         "response instead of scoring a truncated prefix.")
    pb.add_argument("--wildguard-enforce-eager", action="store_true",
                    help="Skip vLLM CUDA graph capture for the WildGuard judge "
                         "engine, trading inference speed for a smaller host-RAM "
                         "bootstrap footprint. Use on tightly memory-capped jobs "
                         "where the judge engine OOMs before it even loads "
                         "weights (see WildGuardScorer.enforce_eager).")
    pb.add_argument("--wildguard-max-num-seqs", type=int, default=32,
                    help="vLLM concurrency cap for the WildGuard judge engine. "
                         "Raise for throughput when GPU VRAM allows more "
                         "concurrent sequences (default matches WildGuardScorer's "
                         "own default).")
    pb.add_argument("--wildguard-max-model-len", type=int, default=4096,
                    help="vLLM context budget for the WildGuard judge engine. "
                         "Must exceed --max-response-tokens plus the classifier "
                         "template + original-prompt overhead, or vLLM raises "
                         "an error before scoring starts.")
    pb.add_argument("--prompt-start", type=int, default=None,
                    help="Assemble only prompts with list index >= this. "
                         "Splits assembly across parallel workers.")
    pb.add_argument("--prompt-end", type=int, default=None,
                    help="Assemble only prompts with list index < this.")
    pb.add_argument("--shard-prefix", type=str, default=None,
                    help="Write shard_<prefix>_NNNN.pt (unique per worker) so "
                         "parallel assembly workers don't clobber each other. "
                         "The loader globs sorted(shard_*.pt), so any unique "
                         "prefix works.")

    args = p.parse_args()
    if args.cmd == "stage_a":
        stage_a(args)
    else:
        stage_b(args)


if __name__ == "__main__":
    main()
