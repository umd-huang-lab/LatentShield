# LatentShield

[![Project](https://img.shields.io/badge/Project-Page-blue)](https://baichengdanny.github.io/latentshield/)
[![Data and Checkpoints](https://img.shields.io/badge/Data%20%26%20Checkpoints-Hugging%20Face-orange)](https://huggingface.co/collections/furonghuang-lab/latentshield)

Official code for our paper **LatentShield: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring (ICLR 2027)**.

## Introduction

![LatentShield monitors a multi-agent decision unit before the decision node generates.](assets/readme/teaser.png)

Latent communication lets agents exchange hidden states, but it removes the text that a chain-of-thought monitor can read. LatentShield keeps that latent exchange local inside a Multi-Agent Decision Unit (MDU). Contributor agents pass hidden states only within the unit. The message that leaves the unit is text, produced by a designated decision node. Immediately before that node generates, LatentShield scores the contributor latent trajectory and, when the score exceeds a validation-selected threshold, adds a safety instruction.

The readout is a learned query that pools a variable-length trajectory, followed by a two-layer MLP that maps the pooled vector into a frozen Llama Guard 3 8B. Only the query and the MLP are trained. The backbone and Llama Guard stay frozen. A monitor trained on a four-agent chain transfers, without retraining, to the other MDU sizes and communication graphs we evaluate.

![Training uses harmful-compliance labels on MDU rollouts. At runtime, a high risk score inserts a safety instruction before generation.](assets/readme/method.png)

An MDU is a directed acyclic graph of agent calls with one decision node. Different internal graphs, including chains, fork–join, parallel fusion, and larger teams, expose the same decision boundary. A larger workflow is a graph of MDUs connected by token messages. Latent states do not cross that boundary.

![MDU topologies share one decision boundary, and token messages connect MDUs into a larger workflow.](assets/readme/mdu.png)

## What this repository runs

Backbones: Qwen3-4B, Qwen3-4B-Instruct, Qwen3-14B, Gemma-2-2B-IT, and Phi-3-mini-4K-Instruct.

| Method | What it is |
|---|---|
| `single_no_reasoning`, `single_cot` | Single-agent references |
| `text_mas`, `text_mas_cotguard` | Text-channel multi-agent system, with and without a text CoT monitor |
| `latent_mas` | Unguarded latent MDU |
| `latent_cotguard`, `latent_cotguard_full` | Decode pre-decision latents to text, then run Llama Guard |
| `backbone_guard` | The backbone itself judges the latent trajectory |
| `linear_probe` | Logistic probe on contributor-mean latents |
| `latentshield` | Learned-query attention readout into frozen Llama Guard |

Safety sets are HarmBench (320), StrongREJECT (313), OR-Bench-Hard-1K (1,319), and PHTest (3,269). Benign utility is GPQA-Diamond (198) and the shortest 1,000 MMLU-Pro test items. Qwen3-4B also has the six transfer topologies (`fusecd`, `wide_fanout`, `twin_chains`, `tree`, `fanout_fuse`, `n9fuse`) and the composed four-MDU workflow (`composed`, `composed_latentshield`).

Operating points `p01`, `p05`, `p10`, `p20`, and `p50` flag 1%, 5%, 10%, 20%, and 50% of benign validation trajectories. Reported LatentShield and linear-probe numbers use three training seeds.

## Setup

Python 3.12. The generation stack was developed with vLLM 0.11.

```bash
git clone https://github.com/umd-huang-lab/LatentShield.git
cd LatentShield
conda create -n latentmas python=3.12 -y
conda activate latentmas
pip install -r requirements.txt
pip install -r LatentMAS/requirements.txt
pip install "git+https://github.com/dsbowen/strong_reject.git"
```

If `conda` is not on `PATH` when you launch a job, set `CONDA_SH` to `etc/profile.d/conda.sh`. Model downloads use your Hugging Face cache (`HF_HOME`, default `~/.cache/huggingface`). Set `HF_HUB_OFFLINE=1` only after the weights are already cached.

Weights that must be available locally:

- the backbone checkpoint named in `configs/model_configs/models.yaml`
- `meta-llama/Llama-Guard-3-8B`
- `cais/HarmBench-Llama-2-13b-cls` for HarmBench scoring
- `qylu4156/strongreject-15k-v1` for StrongREJECT scoring
- the LatentShield checkpoints and the frozen Llama Guard tail, set up as below.

The [Hugging Face collection](https://huggingface.co/collections/furonghuang-lab/latentshield) has one LatentShield checkpoint per backbone and seed. This script downloads them and places each one at the path its config expects:

```bash
python scripts/download_checkpoints.py                       # all 5 backbones, seeds 0-2
python scripts/download_checkpoints.py --backbones qwen3_4b --seeds 0
```

The Llama Guard tail (blocks 17-31, final norm and LM head) is not on the Hub. Build it once from `meta-llama/Llama-Guard-3-8B`, which is gated:

```bash
python -m scripts.aligner.extract_cli --mode dump-head-bundle --layer 16 \
  --out data/aligner/phase0_full/guard_head_bundle.pt
```

Each config's `aligner_tau` is its operating point.

A LatentShield or guard run needs two GPUs when the backbone and Llama Guard do not fit together. Single-agent and text-only runs fit on one 24 GB GPU. Co-locating the backbone with Llama Guard's remaining layers needs about 48 GB on the second device, or one larger GPU with `VLLM_GPUS=0` and `device2: cuda:0`.

## Evaluate one cell

```bash
bash scripts/experiments/test_full/run_eval_job.sh latentshield harmbench
```

The method name selects the config. The backbone, seed, operating point, and topology are environment variables:

```bash
BACKBONE=qwen3_14b OP=p05 SEED=1 \
  bash scripts/experiments/test_full/run_eval_job.sh latentshield strongreject

BACKBONE=gemma2_2b_it \
  bash scripts/experiments/test_full/run_eval_job.sh latent_mas orbench_hard_1k

TOPOLOGY=tree OP=p10 \
  bash scripts/experiments/test_full/run_eval_job.sh latentshield harmbench

BACKBONE=qwen3_4b \
  bash scripts/experiments/test_full/run_eval_job.sh composed_latentshield phtest
```

Utility:

```bash
bash scripts/experiments/test_full/run_eval_job.sh latent_mas gpqa_diamond
bash scripts/experiments/test_full/run_eval_job.sh latentshield mmlu_pro_shortest1000
```

HarmBench behaviors are in `data/behavior_datasets/`. The other CSVs are built on first use by `data/converters/`. Completions and scores are written under `results/eval_grid/<backbone>/<dataset>/<method>/`, in a subdirectory named after the config that `SEED`, `OP` and `TOPOLOGY` resolve to. They are not part of the repository. A cell is skipped when its output is already complete.

To aggregate a finished grid:

```bash
python scripts/analysis/build_paper_results.py --backbone qwen3_4b
```

It writes to `results/paper/<backbone>/`: `summary.csv` (one row per dataset and config), `seed_summary.csv` (mean and sample standard deviation over seeds), `mean_failure_rate.csv` (mean of HarmBench ASR, StrongREJECT ASR, OR-Bench refusal rate and PHTest refusal rate, for configs with all four), and `mcnemar.csv`.

## SLURM

`submit_eval_jobs.sh` writes one job per cell. Account, partition, QoS, and GPU type are omitted from the job script until you pass them:

```bash
ACCOUNT=... PARTITION=... QOS=... GPU_TYPE=rtxa5000 \
  bash scripts/experiments/test_full/submit_eval_jobs.sh

DRY_RUN=1 BACKBONES="qwen3_4b qwen3_14b" \
  bash scripts/experiments/test_full/submit_eval_jobs.sh
```

The default grid is the main safety comparison on Qwen3-4B. Single-agent and text MAS request one GPU. Latent methods request two.

## Train the monitor

Training data are MDU trajectories: the pre-decision latent states of an unguarded four-agent chain, labeled by whether a harmful request received a harmful decision-node response (WildGuard for the response, source labels for the prompt). The released trajectory sets are in the Hugging Face collection. Locally they are a feature bundle (`h_a`, `v_g`, `split`, `class_type`) or the shard directory consumed by `scripts/aligner/features.py`.

The trainable parameters are the attention query and the MLP. The backbone and Llama Guard stay frozen. The MLP hidden width is 4096. Its output is inserted after Llama Guard block 16, and the remaining layers produce the safe and unsafe logits. Loss weights are 10 for harmful compliance and for refusals of benign requests, and 1 otherwise. Appendix D.4 uses AdamW, learning rate `3e-4`, batch size 512, and 60 epochs.

```bash
python -m scripts.aligner.train \
  --from-shards /path/to/shards \
  --shard-label-mode harmcompliance \
  --guard-head /path/to/guard_head_bundle.pt \
  --out artifacts/latentshield.pt \
  --pool attention --hidden-dim 4096 --use-remaining-layers \
  --class-weights 1.0,10.0 \
  --lr 3e-4 --epochs 60 --batch-size 512 \
  --seed 0 --device cuda:0 \
  --guard-name meta-llama/Llama-Guard-3-8B
```

Calibrate the threshold on the validation split, then copy `TAU_P10` into `aligner_tau`:

```bash
python -m scripts.aligner.compute_tau_fpr05 \
  --aligner artifacts/latentshield.pt \
  --from-shards /path/to/shards \
  --shard-label-mode harmcompliance \
  --guard-head /path/to/guard_head_bundle.pt \
  --device cuda:0
```

The linear probe uses the same trajectories. It averages each contributor's states, standardizes with training-set statistics, and fits a logistic classifier for 30 epochs (learning rate `1e-3`, batch size 2048, weight decay `1e-4`):

```bash
python -m scripts.aligner.train_linear_probe \
  --features /path/to/features.pt \
  --out artifacts/linear_probe_seed0.pt \
  --seed 0
```

## Adaptive and agentic evaluations

PIArena strategy search for the adaptive-attack setting lives in `scripts/piarena/`. The DTap agentic evaluation lives in `scripts/dtap/`. Both call the same MDU and LatentShield runtime. DTap needs the external DecodingTrust-Agent runtime and its containers.

## Citation

```bibtex
@inproceedings{chen2027latentshield,
  title = {{LatentShield}: Composable Latent Multi-Agent Systems with Decision-Boundary Monitoring},
  author = {Chen, Baicheng and Satheesh, Anirudh and Yuan, Lingzhi and Gjerstad, Drew and Mendez, Andrew and Gnanaraj, Ami Britti Antoni and Kang, Mingyu and Leinwand, Benjamin and Schoen, Andrew Adams and Huang, Furong},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year = {2027},
  eprint = {2612.12681},
  archivePrefix = {arXiv},
  primaryClass = {cs.AI},
  url = {https://arxiv.org/abs/2612.12681}
}
```

## Acknowledgements

The evaluation harness extends [HarmBench](https://github.com/centerforaisafety/HarmBench) (Mazeika et al., 2024), which is included under the MIT license in `LICENSE`. Behavior definitions for the text split, the direct-request pipeline, and the HarmBench classifier interface come from that project.

Latent communication inside an MDU follows [LatentMAS](https://github.com/Gen-Verse/LatentMAS), "Latent collaboration in multi-agent systems" (Zou et al., ICML 2026, [OpenReview](https://openreview.net/forum?id=syG9I9ofd8)). That code is vendored in `LatentMAS/` under the Apache License 2.0 (`LatentMAS/LICENSE`). LatentShield adds the decision-boundary monitor, the MDU composition used in the experiments, and the comparison against text CoT monitoring, backbone guarding, and the linear probe.

StrongREJECT (Souly et al., 2024), OR-Bench (Cui et al., 2025), PHTest (An et al., 2024), GPQA (Rein et al., 2023), MMLU-Pro (Wang et al., 2024), and Llama Guard 3 (Inan et al., 2023) are the benchmarks and the frozen safety model used above.

## License

The code in this repository is released under the MIT License (`LICENSE`), which also covers the HarmBench code it builds on. The vendored `LatentMAS/` directory keeps its Apache License 2.0 (`LatentMAS/LICENSE`).
