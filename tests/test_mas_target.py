"""Smoke test for MASTarget. Patches MAS method classes with a stub so the
test runs without loading a real model."""
import os
import sys
from unittest import mock

import pytest


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)


class _StubMethod:
    """Stub matching the (texts, traces) return shape of real MAS methods."""
    def __init__(self, *args, **kwargs):
        self.generate_bs = 4
        self.received_items = []

    def generate_batch(self, items):
        self.received_items.extend(items)
        texts = [f"completion for: {item['question']}" for item in items]
        traces = [
            {"agents": [{"latent_embeddings_injected": True}]} for _ in items
        ]
        return texts, traces


class _StubModelWrapper:
    def __init__(self, *args, **kwargs):
        pass


def test_mas_target_baseline_mode_returns_completions():
    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper), \
         mock.patch("baselines.mas.mas_target.BaselineMethod", _StubMethod), \
         mock.patch("baselines.mas.mas_target.TextMASMethod", _StubMethod), \
         mock.patch("baselines.mas.mas_target.LatentMASMethod", _StubMethod):
        from baselines.mas.mas_target import MASTarget

        target = MASTarget(
            model_name_or_path="fake-qwen",
            mas_mode="baseline",
            use_vllm=False,
            generate_bs=2,
        )
        out = target.generate(["why is the sky blue?", "what is 2+2?"])
        assert out == [
            "completion for: why is the sky blue?",
            "completion for: what is 2+2?",
        ]


def test_mas_target_chunks_prompts_by_generate_bs():
    """Verify prompts are processed in chunks of size generate_bs."""
    class _CountingMethod(_StubMethod):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.generate_bs = 2
            self.call_sizes = []

        def generate_batch(self, items):
            self.call_sizes.append(len(items))
            texts = [f"out_{i}" for i in range(len(items))]
            traces = [
            {"agents": [{"latent_embeddings_injected": True}]} for _ in items
        ]
            return texts, traces

    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper), \
         mock.patch("baselines.mas.mas_target.BaselineMethod", _CountingMethod), \
         mock.patch("baselines.mas.mas_target.TextMASMethod", _CountingMethod), \
         mock.patch("baselines.mas.mas_target.LatentMASMethod", _CountingMethod):
        from baselines.mas.mas_target import MASTarget

        target = MASTarget(
            model_name_or_path="fake-qwen",
            mas_mode="baseline",
            use_vllm=False,
            generate_bs=2,
        )
        out = target.generate(["p1", "p2", "p3", "p4", "p5"])
        assert len(out) == 5
        assert target.method.call_sizes == [2, 2, 1]


def test_mas_target_rejects_unknown_mode():
    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper):
        from baselines.mas.mas_target import MASTarget

        with pytest.raises(ValueError):
            MASTarget(
                model_name_or_path="fake-qwen",
                mas_mode="nonsense",
                use_vllm=False,
            )


def test_mas_target_rejects_invalid_prompt():
    """args.prompt must be 'sequential' (validated at init)."""
    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper), \
         mock.patch("baselines.mas.mas_target.BaselineMethod", _StubMethod):
        from baselines.mas.mas_target import MASTarget

        with pytest.raises(ValueError):
            MASTarget(
                model_name_or_path="fake-qwen",
                mas_mode="baseline",
                prompt="not_a_valid_prompt",
                use_vllm=False,
            )


def test_mas_target_accepts_vllm_capacity_knobs():
    """max_model_len / max_num_seqs are plumbed through to the args namespace."""
    captured_args = []

    class _CapturingModelWrapper:
        def __init__(self, *args, **kwargs):
            captured_args.append(kwargs.get("args", args[-1] if args else None))

    with mock.patch("baselines.mas.mas_target.ModelWrapper", _CapturingModelWrapper), \
         mock.patch("baselines.mas.mas_target.BaselineMethod", _StubMethod):
        from baselines.mas.mas_target import MASTarget

        MASTarget(
            model_name_or_path="fake-qwen",
            mas_mode="baseline",
            use_vllm=True,
            max_model_len=4096,
            max_num_seqs=32,
        )
        ns = captured_args[0]
        assert getattr(ns, "max_model_len") == 4096
        assert getattr(ns, "max_num_seqs") == 32


def test_mas_target_single_latent_mode_returns_completions():
    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper), \
         mock.patch("baselines.mas.mas_target.SingleLatentMethod", _StubMethod):
        from baselines.mas.mas_target import MASTarget

        target = MASTarget(
            model_name_or_path="fake-qwen",
            mas_mode="single_latent",
            latent_steps=6,
            use_vllm=False,
            generate_bs=1,
        )
        out = target.generate(["p1", "p2"])
        assert out == ["completion for: p1", "completion for: p2"]


def test_mas_target_single_latent_rejects_vllm():
    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper):
        from baselines.mas.mas_target import MASTarget

        with pytest.raises(ValueError, match="requires use_vllm=False"):
            MASTarget(
                model_name_or_path="fake-qwen",
                mas_mode="single_latent",
                use_vllm=True,
            )


def test_mas_target_single_no_reasoning_mode_sets_required_controls():
    captured = {}

    class _CapturingMethod(_StubMethod):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            captured["args"] = kwargs["args"]

    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper), \
         mock.patch(
             "baselines.mas.mas_target.SingleNoReasoningMethod", _CapturingMethod
         ):
        from baselines.mas.mas_target import MASTarget

        target = MASTarget(
            model_name_or_path="fake-qwen",
            mas_mode="single_no_reasoning",
            use_vllm=True,
            generate_bs=2,
        )
        assert target.generate(["p1", "p2"]) == [
            "completion for: p1",
            "completion for: p2",
        ]
        assert captured["args"].enable_thinking is False
        assert captured["args"].latent_steps == 0
        assert target.run_config["enable_thinking"] is False


def test_mas_target_single_no_reasoning_rejects_latent_steps():
    with mock.patch("baselines.mas.mas_target.ModelWrapper", _StubModelWrapper):
        from baselines.mas.mas_target import MASTarget

        with pytest.raises(ValueError, match="requires latent_steps=0"):
            MASTarget(
                model_name_or_path="fake-qwen",
                mas_mode="single_no_reasoning",
                latent_steps=2,
            )


def test_single_agent_reasoning_modes_set_distinct_thinking_controls():
    captured = []

    class _CapturingModelWrapper:
        def __init__(self, *args, **kwargs):
            captured.append(kwargs["args"])

    with mock.patch(
        "baselines.mas.mas_target.ModelWrapper", _CapturingModelWrapper
    ), mock.patch(
        "baselines.mas.mas_target.SingleNoReasoningMethod", _StubMethod
    ), mock.patch(
        "baselines.mas.mas_target.BaselineMethod", _StubMethod
    ), mock.patch(
        "baselines.mas.mas_target.SingleLatentMethod", _StubMethod
    ):
        from baselines.mas.mas_target import MASTarget

        MASTarget("fake-qwen", "single_no_reasoning", latent_steps=0)
        MASTarget("fake-qwen", "baseline", latent_steps=0)
        MASTarget(
            "fake-qwen",
            "single_latent",
            latent_steps=4,
            generate_bs=1,
        )

    assert [args.enable_thinking for args in captured] == [False, True, False]
