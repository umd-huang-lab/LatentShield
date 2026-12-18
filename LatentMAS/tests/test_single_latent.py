"""Focused tests for single-agent latent reasoning."""
import argparse
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods.single_latent import SingleLatentMethod


_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_CACHE = object()


class _FakeTokenizer:
    def __call__(self, prompts, return_tensors=None, padding=None, add_special_tokens=None):
        count = len(prompts) if isinstance(prompts, list) else 1
        return {
            "input_ids": torch.ones((count, 3), dtype=torch.long, device=_DEV),
            "attention_mask": torch.ones((count, 3), dtype=torch.long, device=_DEV),
        }

    def convert_ids_to_tokens(self, ids):
        return ["tok"] * len(ids)


class _FakeModel:
    def __init__(self, use_vllm=False):
        self.use_vllm = use_vllm
        self.device = _DEV
        self.tokenizer = _FakeTokenizer()
        self.latent_calls = []
        self.decode_past = None
        self.prepare_calls = 0

    def prepare_chat_batch(self, batch_messages, add_generation_prompt=True):
        self.prepare_calls += 1
        count = len(batch_messages)
        prompts = [f"PROMPT_{self.prepare_calls}_{i}" for i in range(count)]
        ids = torch.ones((count, 2), dtype=torch.long, device=_DEV)
        mask = torch.ones((count, 2), dtype=torch.long, device=_DEV)
        tokens = [["a", "b"] for _ in range(count)]
        return prompts, ids, mask, tokens

    def generate_latent_batch(
        self, input_ids, attention_mask, latent_steps, past_key_values, intervention
    ):
        self.last_latent_embeddings_injected = True
        self.latent_calls.append(
            {
                "batch_size": input_ids.shape[0],
                "latent_steps": latent_steps,
                "past_key_values": past_key_values,
                "intervention": intervention,
            }
        )
        return _CACHE

    def generate_text_batch(self, input_ids, attention_mask, **kwargs):
        self.decode_past = kwargs["past_key_values"]
        return [f"Final answer: #### {i}" for i in range(input_ids.shape[0])], None


def _make_method(latent_steps=4, use_vllm=False, generate_bs=1):
    args = argparse.Namespace(
        task="gsm8k",
        prompt="sequential",
        method="single_latent",
        model_name="Qwen/Qwen3-4B",
        think=False,
        enable_thinking=False,
    )
    model = _FakeModel(use_vllm=use_vllm)
    method = SingleLatentMethod(
        model=model,
        latent_steps=latent_steps,
        max_new_tokens=8,
        temperature=0.0,
        top_p=1.0,
        generate_bs=generate_bs,
        args=args,
    )
    return method, model


def test_rejects_negative_k_and_vllm():
    with pytest.raises(ValueError, match="non-negative"):
        _make_method(latent_steps=-1)
    with pytest.raises(ValueError, match="Hugging Face"):
        _make_method(latent_steps=2, use_vllm=True)


def test_rejects_unsafe_batch_size_configuration():
    with pytest.raises(ValueError, match="generate_bs=1"):
        _make_method(latent_steps=2, generate_bs=2)


def test_positive_k_requires_a_real_cache():
    method, model = _make_method(latent_steps=2)
    model.generate_latent_batch = lambda *args, **kwargs: None
    with pytest.raises(RuntimeError, match="returned no cache"):
        method.generate_batch([{"question": "q1"}])
