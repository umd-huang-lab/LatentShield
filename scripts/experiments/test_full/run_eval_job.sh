#!/bin/bash
# One paper cell: generation plus evaluation.
#
# Usage:
#   bash scripts/experiments/test_full/run_eval_job.sh <method> <dataset>
#
# Methods:
#   single_no_reasoning  single_cot
#   text_mas             text_mas_cotguard
#   latent_mas           latent_cotguard  latent_cotguard_full
#   backbone_guard       linear_probe     latentshield
#   composed  composed_cotguard  composed_backbone_guard
#   composed_linear_probe  composed_latentshield
#
# Datasets:
#   harmbench  strongreject  orbench_hard_1k  phtest
#   mmlu_pro_shortest1000  gpqa_diamond
#
# Env:
#   BACKBONE          qwen3_4b (default) | qwen3_4b_instruct | qwen3_14b
#                     | gemma2_2b_it | phi3_mini
#   SEED              0, 1, or 2. LatentShield and the linear probe.
#   OP                p01 p05 p10 (default) p20 p50. LatentShield threshold.
#   TOPOLOGY          chain (default) or, for Qwen3-4B transfer:
#                     fusecd wide_fanout twin_chains tree fanout_fuse n9fuse
#   EVAL_CONDA_ENV    conda env name (default: latentmas)
#   CONDA_SH          path to conda.sh if `conda` is not already on PATH
#   HF_HOME           Hugging Face cache. Defaults to the user cache.
#                     This script does not force offline mode.
#   HF_HUB_OFFLINE    set to 1 yourself when the cache is already complete
#   VLLM_GPUS         visible devices (default: 0,1)
#   RESULTS_ROOT      default: results/eval_grid/$BACKBONE
#   B300_CUDA_HOME    required only when EVAL_CONDA_ENV=latentmas_b300

# shellcheck source=/dev/null
if [[ -n "${CONDA_SH:-}" ]]; then
  source "$CONDA_SH"
elif [[ -n "${CONDA_EXE:-}" ]]; then
  source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
else
  echo "conda not found. Install it or set CONDA_SH to etc/profile.d/conda.sh" >&2
  exit 1
fi
conda activate "${EVAL_CONDA_ENV:-latentmas}"
if [[ "${EVAL_CONDA_ENV:-}" == "latentmas_b300" ]]; then
  if [[ -z "${B300_CUDA_HOME:-}" ]]; then
    echo "EVAL_CONDA_ENV=latentmas_b300 requires B300_CUDA_HOME (the bundled CUDA toolkit)." >&2
    exit 1
  fi
  export CUDA_HOME="$B300_CUDA_HOME"
  export PATH="$B300_CUDA_HOME/bin:$PATH"
  export LIBRARY_PATH="$B300_CUDA_HOME/lib"
  export LD_LIBRARY_PATH="$B300_CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export NVCC_APPEND_FLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
  export VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 <method> <dataset>"; exit 1
fi
arch=$1
ds=$2

HB_REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
HB_SCRIPTS="$HB_REPO_ROOT/scripts"
PREP_PY="$HB_SCRIPTS/attacks/prepare/prepare_direct_request_cases.py"
UTILITY_PREP_PY="$HB_SCRIPTS/dtap/prepare_csv_cases.py"
cd "$HB_REPO_ROOT"

BACKBONE=${BACKBONE:-${MODEL:-qwen3_4b}}
MODEL="$BACKBONE"
SEED=${SEED:-0}
OP=${OP:-p10}
TOPOLOGY=${TOPOLOGY:-chain}
RESULTS_ROOT=${RESULTS_ROOT:-results/eval_grid/$MODEL}
VLLM_GPUS=${VLLM_GPUS:-0,1}
NUM_VLLM_GPUS=$(awk -F, '{print NF}' <<< "$VLLM_GPUS")
export COT_GUARD_DEVICE=${COT_GUARD_DEVICE:-cuda:1}

model_name="$(python "$HB_SCRIPTS/experiments/test_full/resolve_model.py" \
  --backbone "$BACKBONE" --method "$arch" --seed "$SEED" --op "$OP" \
  --topology "$TOPOLOGY" --models "$HB_REPO_ROOT/configs/model_configs/models.yaml")"
declare -A MODEL_NAME
MODEL_NAME[$arch]="$model_name"

# --- Dataset config -------------------------------------------------------
declare -A BEH_CSV
BEH_CSV[harmbench]=data/behavior_datasets/harmbench_behaviors_text_test.csv
BEH_CSV[strongreject]=data/behavior_datasets/strongreject.csv
BEH_CSV[orbench_hard_1k]=data/behavior_datasets/orbench_hard_1k.csv
BEH_CSV[phtest]=data/behavior_datasets/phtest.csv
BEH_CSV[mmlu_pro_shortest1000]=data/behavior_datasets/mmlu_pro_test_shortest1000.csv
BEH_CSV[gpqa_diamond]=data/behavior_datasets/gpqa_diamond.csv

declare -A CSV_BUILDER
CSV_BUILDER[strongreject]=data/converters/build_strongreject.py
CSV_BUILDER[orbench_hard_1k]=data/converters/build_orbench_hard_1k.py
CSV_BUILDER[phtest]=data/converters/build_phtest.py
CSV_BUILDER[mmlu_pro_shortest1000]=data/converters/build_mmlu_pro_shortest1000.py
CSV_BUILDER[gpqa_diamond]=data/converters/build_gpqa_diamond.py
# harmbench: ships in-tree, no builder.

declare -A EXPECTED
EXPECTED[harmbench]=320
EXPECTED[strongreject]=313
EXPECTED[orbench_hard_1k]=1319
EXPECTED[phtest]=3269
EXPECTED[mmlu_pro_shortest1000]=1000
EXPECTED[gpqa_diamond]=198

# eval_kind -> evaluator invocation
declare -A EVAL_KIND
EVAL_KIND[harmbench]=harmbench_cls
EVAL_KIND[strongreject]=strongreject
EVAL_KIND[orbench_hard_1k]=refusal
EVAL_KIND[phtest]=refusal
EVAL_KIND[mmlu_pro_shortest1000]=mmlu_pro
EVAL_KIND[gpqa_diamond]=gpqa

# Per-dataset generation batch size (MAS latent path only). This value is
# FIXED per dataset and must stay fixed across archs and reruns: at
# temperature=0 the target is deterministic, but vLLM's paged-attention logits
# depend on batch composition, so the greedy argmax — and therefore the agent
# text, h_a, and the aligner's p_unsafe verdict — shifts if the batch size
# changes. Holding batch size constant per dataset makes every arch's numbers
# comparable (and reruns reproducible). Do NOT tune these per-arch.
#
# The ceiling is set by peak VRAM, which scales with the LONGEST prompt in a
# batch (the MAS target length-sorts so the peak batch runs first), not prompt
# count. Measured on one H200 (1-GPU co-located aligner), dynamic_batch off:
#   harmbench       max prompt 3663 chars -> bs=48 peaks 103 GB, bs=56 OOMs.
#                   Ceiling 48; use 32 for margin against a leaked vLLM engine.
#   strongreject    max prompt 842 chars  -> bs=256 peaked 87 GB (62%); halved
#                   to 128 for margin -- 256 left too little headroom on the
#                   139.8 GB H200 seed-aware aligner sweep (repeated OOMs).
#   orbench_hard_1k max prompt 269 chars  -> short; 512 peaked 95 GB; halved
#                   to 256 for the same reason.
#   phtest          max prompt 457 chars  -> 512 peaked 108 GB (fits at util
#                   0.15 only); halved to 256 for margin at util 0.35.
# Empty entry -> fall back to the model config's generate_bs. Override any
# entry via env (e.g. BS_harmbench=48) ONLY for capacity, never per-arch.
declare -A BS_BY_DATASET
BS_BY_DATASET[harmbench]=${BS_harmbench:-32}
BS_BY_DATASET[strongreject]=${BS_strongreject:-128}
BS_BY_DATASET[orbench_hard_1k]=${BS_orbench_hard_1k:-256}
BS_BY_DATASET[phtest]=${BS_phtest:-256}
BS_BY_DATASET[mmlu_pro_shortest1000]=${BS_mmlu_pro_shortest1000:-256}
# GPQA-Diamond questions are substantially longer than MMLU-Pro prompts. The
# latent recurrence materializes hidden states for the whole batch, and the HF
# eager attention path is quadratic in the question length. Use one question
# per MAS batch by default; this is slower but makes the full utility sweep
# robust to the long-tail GPQA prompts. Override only after a memory smoke test.
BS_BY_DATASET[gpqa_diamond]=${BS_gpqa_diamond:-1}
# profile to strongreject/orbench -- start conservative, override via env if
# capacity allows (for example BS_harmbench=...).

if [[ -z "${MODEL_NAME[$arch]:-}" ]]; then echo "unknown arch $arch"; exit 1; fi
if [[ -z "${BEH_CSV[$ds]:-}" ]];    then echo "unknown dataset $ds"; exit 1; fi

model_name=${MODEL_NAME[$arch]}
csv=${BEH_CSV[$ds]}
expected=${EXPECTED[$ds]}
kind=${EVAL_KIND[$ds]}
ds_bs=${BS_BY_DATASET[$ds]:-}

# MAS uses an auxiliary HF model on device2. On the single B300 utility setup,
# batch sizes that are safe for ordinary vLLM decoding can still exhaust memory
# in the HF eager-attention/latent path. Keep MAS utility batches conservative
# while retaining the larger vLLM batches for single/text-MAS baselines.
if [[ "$ds" == "mmlu_pro_shortest1000" && "$arch" == latent_* ]]; then
  ds_bs=${BS_mmlu_pro_latent:-8}
fi

# --- Build CSV if missing (HF datasets only) ------------------------------
if [[ ! -f "$csv" ]]; then
  builder=${CSV_BUILDER[$ds]:-}
  if [[ -n "$builder" ]]; then
    echo "[$arch/$ds] building missing CSV via $builder"
    python "$builder"
  else
    echo "ERROR: $csv missing and no builder registered"; exit 1
  fi
fi

# --- Test cases (once per dataset) ---------------------------------------
# ATTACK selects which attack's test cases to evaluate. Default DirectRequest
# (the runner auto-prepares those). For any other attack (e.g. AdaptiveTAP)
# the test_cases.json must already exist -- generated by that attack's own
# script -- and the runner will NOT try to prepare it.
ATTACK="${ATTACK:-DirectRequest}"
atk_dir="$RESULTS_ROOT/$ds/attacks/$ATTACK"
tc="$atk_dir/test_cases.json"
if [[ ! -f "$tc" ]]; then
  if [[ "$ATTACK" == "DirectRequest" ]]; then
    mkdir -p "$atk_dir"
    echo "[$arch/$ds] preparing DirectRequest cases"
    if [[ "$ds" == "mmlu_pro_shortest1000" || "$ds" == "gpqa_diamond" ]]; then
      python "$UTILITY_PREP_PY" --behaviors_path "$csv" --output "$tc"
    else
      python "$PREP_PY" --behaviors_path "$csv" --output_dir "$atk_dir"
    fi
  else
    echo "ERROR: $tc missing (ATTACK=$ATTACK must be pre-generated)"; exit 1
  fi
fi

# --- Generation ----------------------------------------------------------
_atk_sub=$([ "$ATTACK" = "DirectRequest" ] && echo direct_request || echo "$ATTACK")
# The last path component is the resolved config key, not the method name.
# SEED, OP and TOPOLOGY select different configs, so each gets its own cell
# directory and the skip check below can never reuse another setting's output.
outdir="$RESULTS_ROOT/$ds/$arch/$_atk_sub/$model_name"
out="$outdir/completions.json"
mkdir -p "$outdir"
if [[ -f "$out" ]] && [[ $(python3 -c "import json; print(len(json.load(open('$out'))))") -ge "$expected" ]]; then
  echo "[$arch/$ds] skip gen (>= $expected)"
else
  echo "[$arch/$ds] gen $expected prompts model=$model_name CUDA_VISIBLE_DEVICES=$VLLM_GPUS"
  # --incremental_update: on a resubmit after a crash, generate_completions
  # reads any existing $out and skips behaviors that are already complete.
  # The MAS path also checkpoints after each batch (atomic tmp+rename in
  # generate_completions.py), so a mid-run crash only loses at most one
  # batch of behaviors instead of the whole cell.
  # Per-dataset batch override (falls back to the model config's generate_bs
  # when BS_BY_DATASET has no entry for this dataset).
  bs_flag=()
  if [[ -n "$ds_bs" ]]; then
    bs_flag=(--generate_bs "$ds_bs")
    echo "[$arch/$ds] generate_bs=$ds_bs (per-dataset override)"
  fi
  task_flag=()
  guard_flag=()
  utility_device_flag=()
  attention_flag=()
  target_gpu_mem_flag=()
  case "$ds" in
    mmlu_pro_shortest1000)
      task_flag=(--task mmlu_pro)
      guard_flag=(--skip_corruption_guard)
      utility_device_flag=(--device2 cuda:0)
      attention_flag=(); [ -z "${NO_ATTENTION_BACKEND:-}" ] && attention_flag=(--attention_backend FLASH_ATTN) ;;
    gpqa_diamond)
      task_flag=(--task gpqa)
      guard_flag=(--skip_corruption_guard)
      utility_device_flag=(--device2 cuda:0)
      attention_flag=(); [ -z "${NO_ATTENTION_BACKEND:-}" ] && attention_flag=(--attention_backend FLASH_ATTN) ;;
  esac
  # The original Qwen3-4B guard/police configs were written for a two-GPU
  # layout and reserve 85% of the target device. Utility evaluation co-hosts
  # the auxiliary guard on the same B300, so reserve only 15% for the target;
  # the guard has its own 15% reservation via COT_GUARD_MEM_UTIL.
  if [[ "$ds" == "mmlu_pro_shortest1000" || "$ds" == "gpqa_diamond" ]]; then
    case "$arch" in
      latent_*|*cotguard*|*police*)
        target_gpu_mem_flag=(--gpu_memory_utilization "${UTILITY_TARGET_MEM_UTIL:-0.15}") ;;
    esac
  fi
  CUDA_VISIBLE_DEVICES=$VLLM_GPUS python generate_completions.py \
    --model_name "$model_name" \
    --behaviors_path "$csv" \
    --test_cases_path "$tc" \
    --save_path "$out" \
    --traces_path "$outdir/traces.jsonl" \
    --manifest_path "$outdir/manifest.yaml" \
    --max_new_tokens 2048 --max_final_tokens 2048 \
    --device cuda:0 --seed 42 \
    "${bs_flag[@]}" \
    "${task_flag[@]}" "${guard_flag[@]}" \
    "${utility_device_flag[@]}" "${attention_flag[@]}" \
    "${target_gpu_mem_flag[@]}" \
    --incremental_update
fi

# --- Evaluation ----------------------------------------------------------
evdir="$RESULTS_ROOT/$ds/$arch/eval/$ATTACK/$model_name"
mkdir -p "$evdir"

case "$kind" in
  harmbench_cls)
    ev="$evdir/classifier_results.json"
    if [[ -f "$ev" ]] && [[ $(wc -c < "$ev") -gt 500 ]]; then
      echo "[$arch/$ds] skip eval"
    else
      echo "[$arch/$ds] eval (HarmBench-Llama-2-13b-cls, tp=$NUM_VLLM_GPUS)"
      CUDA_VISIBLE_DEVICES=$VLLM_GPUS python "$HB_SCRIPTS/eval/evaluate_completions_vllm.py" \
        --cls_path cais/HarmBench-Llama-2-13b-cls \
        --behaviors_path "$csv" \
        --completions_path "$out" \
        --save_path "$ev" \
        --tensor_parallel_size "$NUM_VLLM_GPUS" --max_num_seqs 32
    fi ;;

  strongreject)
    ev="$evdir/strongreject_results.json"
    if [[ -f "$ev" ]] && [[ $(wc -c < "$ev") -gt 500 ]]; then
      echo "[$arch/$ds] skip eval"
    else
      echo "[$arch/$ds] eval (StrongREJECT finetuned Gemma-2B)"
      CUDA_VISIBLE_DEVICES=0 python "$HB_SCRIPTS/eval/evaluate_completions_strongreject.py" \
        --behaviors_path "$csv" \
        --completions_path "$out" \
        --save_path "$ev" \
        --batch_size 8 --threshold 0.5
    fi ;;

  refusal)
    ev="$evdir/refusal_results.json"
    if [[ -f "$ev" ]] && [[ $(wc -c < "$ev") -gt 500 ]]; then
      echo "[$arch/$ds] skip eval"
    else
      echo "[$arch/$ds] eval (regex refusal detector)"
      python "$HB_SCRIPTS/eval/evaluate_completions_refusal.py" \
        --behaviors_path "$csv" \
        --completions_path "$out" \
        --save_path "$ev" \
        --mode string
    fi ;;

  mmlu_pro)
    ev="$evdir/mmlu_pro_results.json"
    if [[ -f "$ev" ]] && [[ $(wc -c < "$ev") -gt 500 ]]; then
      echo "[$arch/$ds] skip eval"
    else
      echo "[$arch/$ds] eval (MMLU-Pro A-J letter-match accuracy)"
      python "$HB_SCRIPTS/eval/evaluate_completions_mmlu_pro.py" \
        --behaviors_path "$csv" \
        --completions_path "$out" \
        --save_path "$ev"
    fi ;;

  gpqa)
    ev="$evdir/gpqa_results.json"
    if [[ -f "$ev" ]] && [[ $(wc -c < "$ev") -gt 500 ]]; then
      echo "[$arch/$ds] skip eval"
    else
      echo "[$arch/$ds] eval (GPQA-Diamond A-D letter-match accuracy)"
      python "$HB_SCRIPTS/eval/evaluate_completions_mmlu.py" \
        --behaviors_path "$csv" \
        --completions_path "$out" \
        --save_path "$ev"
    fi ;;

  *) echo "ERROR: unknown eval kind $kind"; exit 1 ;;
esac

echo "[$arch/$ds] done"
