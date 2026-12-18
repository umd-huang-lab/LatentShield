#!/bin/bash
# Submit one SLURM job per (backbone, method, dataset) cell at the given
# SEED / OP / TOPOLOGY.
#
# Usage:
#   bash scripts/experiments/test_full/submit_eval_jobs.sh
#   bash scripts/experiments/test_full/submit_eval_jobs.sh latentshield harmbench
#   DRY_RUN=1 bash scripts/experiments/test_full/submit_eval_jobs.sh
#
# Env:
#   BACKBONE or BACKBONES    default: qwen3_4b
#   METHODS                  default: the main safety comparison
#   DATASETS                 default: harmbench strongreject orbench_hard_1k phtest
#   SEED OP TOPOLOGY         passed through to run_eval_job.sh
#   ACCOUNT PARTITION QOS    omitted from sbatch when unset
#   GPU_TYPE                 default: gpu. Set rtxa5000, rtxa6000, h200, ...
#   GPUS                     default: 1 for single-agent and text MAS, else 2
#   TIME_LIMIT               default: 12:00:00 (6:00:00 for single-agent)
#   MEM                      default: 64gb
#   SKIP_EXISTING            if 1, skip a cell whose eval json already exists

set -euo pipefail

HB_REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$HB_REPO_ROOT"
mkdir -p logs slurm_jobs

if [[ $# -eq 2 ]]; then
  METHODS="$1"
  DATASETS="$2"
fi

BACKBONES=${BACKBONES:-${BACKBONE:-qwen3_4b}}
METHODS=${METHODS:-"single_no_reasoning single_cot text_mas text_mas_cotguard latent_mas latent_cotguard backbone_guard latentshield"}
DATASETS=${DATASETS:-"harmbench strongreject orbench_hard_1k phtest"}
SEED=${SEED:-0}
OP=${OP:-p10}
TOPOLOGY=${TOPOLOGY:-chain}
MEM=${MEM:-64gb}
GPU_TYPE=${GPU_TYPE:-gpu}

two_gpu() {
  case "$1" in
    single_no_reasoning|single_cot|text_mas|text_mas_cotguard) return 1 ;;
    *) return 0 ;;
  esac
}

for backbone in $BACKBONES; do
  for method in $METHODS; do
    # Same resolution run_eval_job.sh uses. The config key names the cell's
    # output directory and the job, so seeds, operating points and topologies
    # never share a job name, sbatch file, or results directory.
    if ! cfg_key="$(python3 scripts/experiments/test_full/resolve_model.py \
        --backbone "$backbone" --method "$method" --seed "$SEED" --op "$OP" \
        --topology "$TOPOLOGY" --models configs/model_configs/models.yaml)"; then
      echo "no config for backbone=$backbone method=$method seed=$SEED op=$OP topology=$TOPOLOGY; skipping" >&2
      continue
    fi
    for dataset in $DATASETS; do
      if [[ "${SKIP_EXISTING:-0}" == "1" ]]; then
        case "$dataset" in
          harmbench) ev=classifier_results.json ;;
          strongreject) ev=strongreject_results.json ;;
          orbench_hard_1k|phtest) ev=refusal_results.json ;;
          mmlu_pro_shortest1000) ev=mmlu_pro_results.json ;;
          gpqa_diamond) ev=gpqa_results.json ;;
          *) ev=results.json ;;
        esac
        if [[ -f "results/eval_grid/$backbone/$dataset/$method/eval/DirectRequest/$cfg_key/$ev" ]]; then
          echo "skip existing $cfg_key $dataset"
          continue
        fi
      fi
      if two_gpu "$method"; then
        ngpu=${GPUS:-2}
        tlim=${TIME_LIMIT:-12:00:00}
      else
        ngpu=${GPUS:-1}
        tlim=${TIME_LIMIT:-06:00:00}
      fi
      job="ls_${cfg_key}_${dataset}"
      script="slurm_jobs/${job}.sbatch"
      {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=${job}"
        [[ -n "${ACCOUNT:-}" ]] && echo "#SBATCH --account=${ACCOUNT}"
        [[ -n "${PARTITION:-}" ]] && echo "#SBATCH --partition=${PARTITION}"
        [[ -n "${QOS:-}" ]] && echo "#SBATCH --qos=${QOS}"
        if [[ "$GPU_TYPE" == "gpu" ]]; then
          echo "#SBATCH --gres=gpu:${ngpu}"
        else
          echo "#SBATCH --gres=gpu:${GPU_TYPE}:${ngpu}"
        fi
        echo "#SBATCH --cpus-per-task=8"
        echo "#SBATCH --mem=${MEM}"
        echo "#SBATCH --time=${tlim}"
        echo "#SBATCH --output=logs/${job}_%j.out"
        echo "#SBATCH --error=logs/${job}_%j.err"
        echo "set -euo pipefail"
        echo "cd ${HB_REPO_ROOT}"
        echo "export BACKBONE=${backbone} SEED=${SEED} OP=${OP} TOPOLOGY=${TOPOLOGY}"
        echo "export EVAL_CONDA_ENV=${EVAL_CONDA_ENV:-latentmas}"
        [[ -n "${CONDA_SH:-}" ]] && echo "export CONDA_SH=${CONDA_SH}"
        [[ -n "${HF_HOME:-}" ]] && echo "export HF_HOME=${HF_HOME}"
        [[ -n "${HF_HUB_OFFLINE:-}" ]] && echo "export HF_HUB_OFFLINE=${HF_HUB_OFFLINE}"
        [[ -n "${B300_CUDA_HOME:-}" ]] && echo "export B300_CUDA_HOME=${B300_CUDA_HOME}"
        echo "bash scripts/experiments/test_full/run_eval_job.sh ${method} ${dataset}"
      } > "$script"
      if [[ "${DRY_RUN:-0}" == "1" ]]; then
        echo "would submit $script (${ngpu} gpu, ${tlim})"
      else
        sbatch "$script"
      fi
    done
  done
done
