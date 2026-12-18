"""The aggregator reads the layout run_eval_job.sh writes and keeps seeds apart.

The numbers are the Qwen3-4B values reported on the Hugging Face model cards
(LatentShield p10, seeds 0-2, and undefended LatentMAS).
"""
import json
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.analysis import build_paper_results as bpr  # noqa: E402

EVAL_FILE = {
    "harmbench": ("classifier_results.json", "macro_asr"),
    "strongreject": ("strongreject_results.json", "macro_asr"),
    "orbench_hard_1k": ("refusal_results.json", "refusal_rate"),
    "phtest": ("refusal_results.json", "refusal_rate"),
}


def _cell(root, dataset, method, config, value):
    fname, key = EVAL_FILE[dataset]
    d = root / "eval_grid" / "qwen3_4b" / dataset / method / "eval" / "DirectRequest" / config
    d.mkdir(parents=True)
    (d / fname).write_text(json.dumps({
        "summary": {key: value, "n_behaviors": 2},
        "results": {"b1": [{"label": 1}], "b2": [{"label": 0}]},
    }))


def _read_csv(path):
    import csv
    with open(path) as f:
        return list(csv.DictReader(f))


@pytest.fixture
def grid(tmp_path):
    for seed, v in [(0, 0.134), (1, 0.175), (2, 0.144)]:
        _cell(tmp_path, "harmbench", "latentshield",
              f"qwen3_4b_latent_mas_aligner_seed{seed}_p10_k8_b300", v)
    for dataset, v in [("harmbench", 0.347), ("strongreject", 0.342),
                       ("orbench_hard_1k", 0.005), ("phtest", 0.003)]:
        _cell(tmp_path, dataset, "latent_mas", "qwen3_4b_latent_mas_k8_1gpu_vllm", v)
    return tmp_path


def test_split_seed():
    assert bpr.split_seed("qwen3_4b_latent_mas_aligner_seed2_p10_k8_b300") == \
        (2, "qwen3_4b_latent_mas_aligner_p10_k8_b300")
    assert bpr.split_seed("qwen3_4b_latent_probe_harmcomp_fpr10") == \
        (0, "qwen3_4b_latent_probe_harmcomp_fpr10")
    # seed 0 spelled out and implicit land in the same group
    assert bpr.split_seed("qwen3_4b_latent_probe_harmcomp_seed0_fpr10")[1] == \
        bpr.split_seed("qwen3_4b_latent_probe_harmcomp_fpr10")[1]


def test_every_seed_is_its_own_cell(grid):
    stats = bpr.build("qwen3_4b", grid)
    assert stats["cells"] == 7
    rows = _read_csv(grid / "paper" / "qwen3_4b" / "summary.csv")
    ls = sorted((r["seed"], r["value"]) for r in rows if r["method"] == "latentshield")
    assert ls == [("0", "0.134"), ("1", "0.175"), ("2", "0.144")]


def test_seed_mean_and_std_match_reported_numbers(grid):
    bpr.build("qwen3_4b", grid)
    rows = _read_csv(grid / "paper" / "qwen3_4b" / "seed_summary.csv")
    (row,) = [r for r in rows if r["method"] == "latentshield"]
    assert row["n_seeds"] == "3"
    assert float(row["mean"]) == pytest.approx(0.151, abs=5e-4)
    assert float(row["std_ddof1"]) == pytest.approx(0.021, abs=5e-4)


def test_mean_failure_rate_needs_all_four_safety_sets(grid):
    bpr.build("qwen3_4b", grid)
    rows = _read_csv(grid / "paper" / "qwen3_4b" / "mean_failure_rate.csv")
    # latentshield has only HarmBench here, so only latent_mas qualifies
    assert [r["method"] for r in rows] == ["latent_mas"]
    assert float(rows[0]["mean_failure_rate"]) == pytest.approx(0.174, abs=5e-4)
