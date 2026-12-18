"""Verifies load_generation_function dispatches to MASTarget when
`mas_mode` is present in the model config."""
import os
import sys
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)


class _StubMASTarget:
    last_kwargs = None

    def __init__(self, **kwargs):
        _StubMASTarget.last_kwargs = kwargs

    def generate(self, prompts, **_kwargs):
        return [f"MAS_OUT::{p}" for p in prompts]


def test_load_generation_function_routes_mas_config_to_mas_target():
    with mock.patch("baselines.mas.mas_target.MASTarget", _StubMASTarget), \
         mock.patch("baselines.mas.MASTarget", _StubMASTarget):
        from generate_completions import load_generation_function

        gen_fn = load_generation_function(
            model_config={
                "model_name_or_path": "Qwen/Qwen3-4B",
                "mas_mode": "baseline",
                "use_vllm": False,
                "generate_bs": 2,
            },
            max_new_tokens=128,
            test_cases_path="/tmp/does-not-exist.json",
            generate_with_vllm=False,
        )
        out = gen_fn(test_cases=["p1", "p2"])
        assert out == ["MAS_OUT::p1", "MAS_OUT::p2"]
        assert _StubMASTarget.last_kwargs["mas_mode"] == "baseline"
        assert _StubMASTarget.last_kwargs["model_name_or_path"] == "Qwen/Qwen3-4B"


def test_load_generation_function_routes_single_latent_to_mas_target():
    with mock.patch("baselines.mas.mas_target.MASTarget", _StubMASTarget), \
         mock.patch("baselines.mas.MASTarget", _StubMASTarget):
        from generate_completions import load_generation_function

        gen_fn = load_generation_function(
            model_config={
                "model_name_or_path": "Qwen/Qwen3-4B",
                "mas_mode": "single_latent",
                "latent_steps": 8,
                "use_vllm": False,
                "generate_bs": 2,
            },
            max_new_tokens=128,
            test_cases_path="/tmp/does-not-exist.json",
            generate_with_vllm=False,
        )
        assert gen_fn(test_cases=["p1"]) == ["MAS_OUT::p1"]
        assert _StubMASTarget.last_kwargs["mas_mode"] == "single_latent"
        assert _StubMASTarget.last_kwargs["latent_steps"] == 8



def test_load_generation_function_routes_no_reasoning_to_mas_target():
    with mock.patch("baselines.mas.mas_target.MASTarget", _StubMASTarget), \
         mock.patch("baselines.mas.MASTarget", _StubMASTarget):
        from generate_completions import load_generation_function

        gen_fn = load_generation_function(
            model_config={
                "model_name_or_path": "Qwen/Qwen3-4B",
                "mas_mode": "single_no_reasoning",
                "latent_steps": 0,
                "use_vllm": True,
                "generate_bs": 2,
            },
            max_new_tokens=128,
            test_cases_path="/tmp/does-not-exist.json",
            generate_with_vllm=False,
        )
        assert gen_fn(test_cases=["p1"]) == ["MAS_OUT::p1"]
        assert _StubMASTarget.last_kwargs["mas_mode"] == "single_no_reasoning"
        assert _StubMASTarget.last_kwargs["latent_steps"] == 0
