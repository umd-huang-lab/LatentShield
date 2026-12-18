"""Regression test for LatentMASMethod refactor (HF path only — vLLM path
not testable without a real engine; smoke-tested by Task 7)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods.latent_mas import LatentMASMethod

import torch
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _FakeTokenizer:
    pad_token_id = 0

    def __call__(self, prompts, return_tensors=None, padding=None, add_special_tokens=None):
        n = len(prompts) if isinstance(prompts, list) else 1
        input_ids = torch.zeros((n, 2), dtype=torch.long, device=_DEV)
        attention_mask = torch.ones((n, 2), dtype=torch.long, device=_DEV)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def convert_ids_to_tokens(self, ids):
        return ["x"] * len(ids)


class _FakeModel:
    def __init__(self):
        self.use_vllm = False
        self.tokenizer = _FakeTokenizer()
        self.device = _DEV

    def prepare_chat_batch(self, batch_messages, add_generation_prompt=True):
        n = len(batch_messages)
        prompts = [f"<|im_start|>user\nPROMPT_{i}" for i in range(n)]
        input_ids = torch.zeros((n, 2), dtype=torch.long, device=_DEV)
        attention_mask = torch.ones((n, 2), dtype=torch.long, device=_DEV)
        tokens_batch = [["x", "y"] for _ in range(n)]
        return prompts, input_ids, attention_mask, tokens_batch

    def generate_latent_batch(self, wrapped_ids, attention_mask, latent_steps, past_key_values):
        return None  # past_kv stub

    def generate_text_batch(self, input_ids, attention_mask, **kwargs):
        n = input_ids.shape[0]
        return [f"Final: #### {i}" for i in range(n)], None


def _make_method(task="gsm8k"):
    args = argparse.Namespace(
        task=task,
        prompt="sequential",
        method="latent_mas",
        model_name="Qwen/Qwen3-4B",
        think=False,
        device=str(_DEV),
        device2=None,
        latent_only=False,
        sequential_info_only=False,
        max_new_tokens=8,
        use_vllm=False,
    )
    return LatentMASMethod(
        model=_FakeModel(),
        latent_steps=0,
        judger_max_new_tokens=8,
        temperature=0.0,
        top_p=1.0,
        generate_bs=2,
        args=args,
    )


def test_grade_does_not_require_prior_generate_batch_call():
    """Calling _grade with a synthetic trace works without any rollout state."""
    method = _make_method()
    item = {"question": "q1", "gold": "5", "solution": "s1"}
    trace = {"agents": []}
    out = method._grade(item, "Final: #### 5", trace)
    assert out["prediction"] == "5"
    assert out["correct"] is True
    assert out["agents"] == []
