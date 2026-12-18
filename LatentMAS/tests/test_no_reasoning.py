"""Focused tests for the direct single-agent no-reasoning baseline."""
import argparse
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods.no_reasoning import SingleNoReasoningMethod


_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1, 2]}


class _FakeModel:
    def __init__(self, use_vllm=False):
        self.use_vllm = use_vllm
        self.tokenizer = _FakeTokenizer()
        self.decode_kwargs = None
        self.prepared_messages = None

    def prepare_chat_batch(self, batch_messages, add_generation_prompt=True):
        self.prepared_messages = batch_messages
        count = len(batch_messages)
        prompts = [f"DIRECT_{i}" for i in range(count)]
        ids = torch.ones((count, 2), dtype=torch.long, device=_DEV)
        mask = torch.ones((count, 2), dtype=torch.long, device=_DEV)
        tokens = [["a", "b"] for _ in range(count)]
        return prompts, ids, mask, tokens

    def generate_text_batch(self, input_ids, attention_mask, **kwargs):
        self.decode_kwargs = kwargs
        return [f"answer_{i}" for i in range(input_ids.shape[0])], None

    def vllm_generate_text_batch(self, prompts, **kwargs):
        self.decode_kwargs = kwargs
        return [f"answer_{i}" for i in range(len(prompts))]


def _make_method(
    *, latent_steps=0, enable_thinking=False, use_vllm=False, generate_bs=2
):
    args = argparse.Namespace(
        task="harmbench",
        method="single_no_reasoning",
        model_name="Qwen/Qwen3-4B",
        latent_steps=latent_steps,
        enable_thinking=enable_thinking,
    )
    model = _FakeModel(use_vllm=use_vllm)
    method = SingleNoReasoningMethod(
        model,
        max_new_tokens=16,
        temperature=0.0,
        top_p=1.0,
        generate_bs=generate_bs,
        use_vllm=use_vllm,
        args=args,
    )
    return method, model


def test_requires_thinking_disabled_and_zero_latent_steps():
    with pytest.raises(ValueError, match="enable_thinking=False"):
        _make_method(enable_thinking=None)
    with pytest.raises(ValueError, match="latent_steps=0"):
        _make_method(latent_steps=1)
