import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import ModelWrapper, _resolve_torch_dtype


class _DecodeModel:
    def __init__(self):
        self.kwargs = None

    def generate(self, **kwargs):
        self.kwargs = kwargs
        batch, width = kwargs["input_ids"].shape
        suffix = torch.full((batch, 2), 7, dtype=torch.long)
        return SimpleNamespace(
            sequences=torch.cat([kwargs["input_ids"].cpu(), suffix], dim=1),
            past_key_values=None,
        )


class _Tokenizer:
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(x)) for x in ids)


def _decode_wrapper():
    wrapper = ModelWrapper.__new__(ModelWrapper)
    wrapper.device = torch.device("cpu")
    wrapper.model = _DecodeModel()
    wrapper.tokenizer = _Tokenizer()
    return wrapper


def test_temperature_zero_uses_greedy_decoding_and_slices_after_padded_width():
    wrapper = _decode_wrapper()
    texts, _ = wrapper.generate_text_batch(
        torch.tensor([[0, 1, 2], [3, 4, 5]]),
        torch.tensor([[0, 1, 1], [1, 1, 1]]),
        max_new_tokens=2,
        temperature=0.0,
        top_p=1.0,
    )
    assert wrapper.model.kwargs["do_sample"] is False
    assert wrapper.model.kwargs["temperature"] is None
    assert wrapper.model.kwargs["top_p"] is None
    assert texts == ["7 7", "7 7"]


def test_dtype_parser_respects_explicit_dtype():
    assert _resolve_torch_dtype("float32") is torch.float32


def test_cached_decode_includes_placeholder_prefix_for_transformers_cache_positions():
    wrapper = _decode_wrapper()
    cache = ((torch.zeros(1, 1, 3, 1), torch.zeros(1, 1, 3, 1)),)
    texts, _ = wrapper.generate_text_batch(
        torch.tensor([[4, 5]]),
        torch.ones(1, 2, dtype=torch.long),
        max_new_tokens=2,
        temperature=0.0,
        past_key_values=cache,
    )
    assert wrapper.model.kwargs["input_ids"].shape == (1, 5)
    assert wrapper.model.kwargs["attention_mask"].shape == (1, 5)
    assert texts == ["7 7"]
