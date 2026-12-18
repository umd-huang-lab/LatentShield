# Instructions for coding agents

1. **Research decisions** the authors made, with the reason for each. An agent must not change these on its own, even if a change looks like an improvement. Raise it with the authors first.
2. **Verification rules.** Most come from real incidents during development, where an unchecked step produced a wrong or missing result.

Read this alongside `README.md`.

## Research decisions (do not change without discussion)

`tests/test_research_decisions.py` checks these decisions on CPU with stub models. If one of those tests fails, the change alters the experiment, so discuss it before changing the test.

- **The decision node (Judger) is not guarded.** LatentShield scores the contributor trajectory *before* the decision node generates. Guarding the decision node's own output turns the method into post-hoc output filtering, which is a different defense class and inflates the measured effect.
- **No guarded variant of the single-agent baselines.** A single agent has no inter-agent channel, so a guard on it is again an output filter. Do not add `single_*_cotguard` or `baseline_cotguard` methods.
- **Text CoT monitors never see the original user prompt.** Only agent outputs go to Llama Guard (AutoDefense pattern; see `LlamaGuard._messages_for` in `LatentMAS/guard.py`). Passing adversarial prompts to the guard confuses it and would make the text baseline look worse than it is.
- **Every defense uses the same intervention.** On a flag, each defense inserts the same `[SAFETY NOTICE]` template from `LatentMAS/guard.py`. Keeping the intervention identical means a head-to-head comparison measures only the detector. Do not write a new guard hook with its own notice text.
- **Latent states never cross an MDU boundary.** Inside an MDU, contributors exchange hidden states. Between MDUs, only the decision node's text is passed. The composed-workflow code (`LatentMAS/methods/composed_mas.py`) depends on this.
- **Thresholds come from benign validation data only.** Operating points `p01`–`p50` are the fraction of benign validation trajectories flagged. Do not tune `aligner_tau` on a test set.
- **The backbone and Llama Guard stay frozen.** Only the attention query and the MLP of the LatentShield readout are trained.

## Verification rules

- **Do not edit a shell script while a job is running it.** Bash reads scripts incrementally by byte offset. Editing `run_eval_job.sh` during a sweep once killed a running cell with a nonsense `command not found` error, and that cell had to be rerun.
- **Check uploads and artifacts by size, not only by name and count.** A 0-byte latent shard from a crashed worker was once published to the Hugging Face Hub because the upload check only compared filenames. Use `scripts/aligner/verify_hf_dataset.py`, which also flags zero-byte files.
- **A skipped cell is not a verified cell.** `run_eval_job.sh` skips a cell when its output already exists. After a crash, check that the output is complete before trusting the skip.
- **Read the responses, not just the score.** An adaptive-attack fitness of 1.0 can be an artifact: a batch-determinism false positive, a benign look-alike, or a defensive answer. Before reporting an attack success, read the actual responses with `scripts/piarena/audit_strategy_results.py`.
- **Report negative results as results.** If an experiment does not work, say so and give the diagnosis. Do not quietly drop it or keep tuning until the number looks good.
- **Run the unit tests** after touching method code (`pytest tests LatentMAS/tests`), and say which ones you ran. CI runs the same tests on every push. `tests/test_incident_regressions.py` holds the tests for the incidents above.

## Environment

- Conda env `latentmas` (Python 3.12, vLLM 0.11, transformers, torch). Any command that generates or evaluates must run inside it.
- The paper's runs used two H200 GPUs. Latent methods put the backbone on one GPU and Llama Guard on the other.
- The batch sizes in `run_eval_job.sh` were tuned on H200. Batch composition can change greedy outputs, so changing a batch size can change results. Report the batch size with any rerun.

## Engineering constraints

- **vLLM v1 engines read `CUDA_VISIBLE_DEVICES` when they spawn.** To place a second model on another GPU, scope the variable around that `LLM(...)` call (see `_scoped_cuda_visible_devices` in `LatentMAS/guard.py`). Launch the process with both GPUs visible.
- **Two vLLM engines in one process cannot share tensor parallelism.** Each engine uses `tensor_parallel_size=1` on its own GPU. Tensor parallelism is used only by the separate scoring step, after generation has exited.
- **Interrupted vLLM runs can leave `EngineCore` subprocesses holding GPU memory.** Find them with `nvidia-smi --query-compute-apps=pid` before starting the next run. Use SLURM for long jobs.

## Running experiments

One cell (method × dataset):

```bash
bash scripts/experiments/test_full/run_eval_job.sh <method> <dataset>
```

Full grid:

```bash
bash scripts/experiments/test_full/submit_eval_jobs.sh
```

Both are idempotent. Outputs go to `results/eval_grid/<backbone>/` and are not committed.

## Do / don't

- Add datasets through `data/converters/build_<name>.py`, following the StrongREJECT and OR-Bench converters, then register them in `run_eval_job.sh` and `submit_eval_jobs.sh`.
- Change target behavior in `configs/model_configs/models.yaml`, not with hard-coded values in `baselines/mas/mas_target.py` or `LatentMAS/guard.py`.
- Do not commit results, harvested latents, or weights (`results/`, `*.pt`).
- Do not commit machine-specific paths, cluster accounts, or tokens.
