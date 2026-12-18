"""Regression test for TextMASMethod refactor."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods.text_mas import TextMASMethod

import torch
_DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class _FakeModel:
    def __init__(self):
        self.use_vllm = False
        self._call_count = 0
        self.token_budgets = []

    def prepare_chat_batch(self, batch_messages, add_generation_prompt=True):
        n = len(batch_messages)
        prompts = [f"PROMPT_{self._call_count}_{i}" for i in range(n)]
        input_ids = torch.zeros((n, 1), dtype=torch.long, device=_DEV)
        attention_mask = torch.ones((n, 1), dtype=torch.long, device=_DEV)
        tokens_batch = [["x"] for _ in range(n)]
        return prompts, input_ids, attention_mask, tokens_batch

    def generate_text_batch(self, input_ids, attention_mask, **kwargs):
        self.token_budgets.append(kwargs["max_new_tokens"])
        self._call_count += 1
        n = input_ids.shape[0]
        if self._call_count == 4:  # Judger turn
            return [f"Final answer: #### {i}" for i in range(n)], None
        return [f"AGENT_{self._call_count}_OUT_{i}" for i in range(n)], None


def _make_method(task="gsm8k"):
    args = argparse.Namespace(
        task=task,
        prompt="sequential",
        method="text_mas",
        model_name="fake-qwen",
        think=False,
        text_mas_context_length=-1,
    )
    return TextMASMethod(
        model=_FakeModel(),
        max_intermediate_tokens=3,
        max_final_tokens=8,
        temperature=0.0,
        top_p=1.0,
        generate_bs=2,
        args=args,
    )


def test_grade_does_not_require_prior_generate_batch_call():
    """Calling _grade with a synthetic trace works without any rollout state."""
    method = _make_method()
    item = {"question": "q1", "gold": "5", "solution": "s1"}
    trace = {"agents": [], "context": ""}
    out = method._grade(item, "The answer is #### 5", trace)
    assert out["prediction"] == "5"
    assert out["correct"] is True
    assert out["agents"] == []
    assert out["context"] == ""
