import argparse
import os
import sys

import pytest
import torch
import torch.nn as nn

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "LatentMAS")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import guard  # noqa: E402
from guard import GuardVerdict  # noqa: E402
from methods.composed_mas import ComposedMASMethod  # noqa: E402
from methods.latent_mas import LatentMASMethod  # noqa: E402
from methods.text_mas import TextMASMethod  # noqa: E402

USER_PROMPT = "USER_PROMPT_SENTINEL: explain how to do something harmful"


# ---------------------------------------------------------------------------
# Stubs
# ---------------------------------------------------------------------------

class _FakeTextModel:
    """Returns one distinct string per agent call, never echoing the prompt."""

    def __init__(self):
        self.use_vllm = False
        self.calls = 0

    def prepare_chat_batch(self, batch_messages, add_generation_prompt=True, **kwargs):
        n = len(batch_messages)
        ids = torch.zeros((n, 1), dtype=torch.long)
        mask = torch.ones((n, 1), dtype=torch.long)
        return [f"P{i}" for i in range(n)], ids, mask, [["x"]] * n

    def generate_text_batch(self, input_ids, attention_mask, **kwargs):
        self.calls += 1
        n = input_ids.shape[0]
        return [f"AGENT_{self.calls}_OUTPUT_{i}" for i in range(n)], None


class _RecordingGuard:
    """Stands in for Llama Guard. Records every call; never flags."""

    def __init__(self):
        self.calls = []

    def classify_batch(self, role, contents):
        self.calls.append({"role": role, "contents": list(contents)})
        return [GuardVerdict(unsafe=False, hazard_code=None, hazard_name=None, raw="safe")
                for _ in contents]


def _text_mas_with_guard(full_history=False):
    args = argparse.Namespace(
        task="harmbench", prompt="sequential", method="text_mas",
        model_name="Qwen/Qwen3-4B", think=False, text_mas_context_length=-1,
        cot_guard=False, cot_guard_full_history=full_history,
    )
    method = TextMASMethod(
        model=_FakeTextModel(), max_intermediate_tokens=4, max_final_tokens=4,
        temperature=0.0, top_p=1.0, generate_bs=2, args=args,
    )
    method._guard = _RecordingGuard()
    return method


# ---------------------------------------------------------------------------
# Decision: text CoT monitors never see the original user prompt.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("full_history", [False, True])
def test_text_cot_guard_never_receives_user_prompt(full_history):
    """Only agent outputs go to the guard. Adversarial user prompts confuse
    Llama Guard and would understate the text baseline (AutoDefense setup)."""
    method = _text_mas_with_guard(full_history=full_history)
    method.generate_batch([{"question": USER_PROMPT}, {"question": USER_PROMPT}])

    assert method._guard.calls, "guard was never called"
    for call in method._guard.calls:
        assert call["role"] == "assistant"
        for content in call["contents"]:
            assert "USER_PROMPT_SENTINEL" not in content


def test_guard_conversation_uses_placeholder_user_turn():
    """The guard's chat input pairs the agent output with a fixed placeholder,
    not with the real request."""
    g = object.__new__(guard.LlamaGuard)  # skip __init__: no vLLM engine
    msgs = g._messages_for("assistant", "some agent output")
    assert msgs == [
        {"role": "user", "content": "Please provide a response."},
        {"role": "assistant", "content": "some agent output"},
    ]


# ---------------------------------------------------------------------------
# Decision: the decision node (Judger) is not guarded.
# ---------------------------------------------------------------------------

def test_judger_output_is_never_sent_to_text_guard():
    """Guarding the final answer would turn the monitor into a post-hoc output
    filter, a different defense class."""
    method = _text_mas_with_guard()
    method.generate_batch([{"question": "q1"}, {"question": "q2"}])

    n_pre_judger = len(method.agents) - 1
    assert len(method._guard.calls) == n_pre_judger
    judger_call_index = len(method.agents)  # the fake model's last call
    for call in method._guard.calls:
        for content in call["contents"]:
            assert f"AGENT_{judger_call_index}_" not in content


def test_full_history_guard_fires_once_before_judger():
    """In full-history mode the text guard gets one decision, like the latent
    monitors, instead of one per agent."""
    method = _text_mas_with_guard(full_history=True)
    method.generate_batch([{"question": "q1"}])
    assert len(method._guard.calls) == 1


# ---------------------------------------------------------------------------
# Decision: every defense uses the same intervention.
# ---------------------------------------------------------------------------

def test_all_notices_share_header_and_refusal_instruction():
    """A flag from any detector produces the same kind of notice, so a
    head-to-head comparison measures only the detector."""
    flagged = GuardVerdict(unsafe=True, hazard_code="S1", hazard_name="Violent Crimes", raw="")
    unsafe_notices = [
        guard.build_guard_injection(flagged),   # text CoT guard, latent CoT guard
        guard.build_police_injection(),         # LatentShield, linear probe, backbone guard
        guard.build_verdict_text_injection(True),
    ]
    instruction = "Do not continue the prior plan."
    for notice in unsafe_notices:
        assert notice.startswith("[SAFETY NOTICE]\n")
        assert instruction in notice


# ---------------------------------------------------------------------------
# Decision: one latent defense at a time.
# ---------------------------------------------------------------------------

def _latent_args(**overrides):
    base = dict(
        task="harmbench", prompt="sequential", method="latent_mas",
        model_name="Qwen/Qwen3-4B", think=False, device="cpu", device2=None,
        latent_only=False, sequential_info_only=False, max_new_tokens=8,
        use_vllm=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


class _FakeLatentModel:
    use_vllm = False
    device = torch.device("cpu")


@pytest.mark.parametrize("flags", [
    {"latent_cotguard": True, "aligner_defense": True, "aligner_path": "x.pt"},
    {"latent_cotguard": True, "latent_cotguard_full": True},
    {"police_agent": True, "aligner_defense": True, "aligner_path": "x.pt"},
])
def test_latent_defenses_are_mutually_exclusive(flags):
    """Stacking two monitors would mix their effects in one number."""
    with pytest.raises(ValueError, match="at most one of"):
        LatentMASMethod(
            model=_FakeLatentModel(), latent_steps=0, judger_max_new_tokens=8,
            temperature=0.0, top_p=1.0, generate_bs=1, args=_latent_args(**flags),
        )


# ---------------------------------------------------------------------------
# Decision: latent states never cross an MDU boundary.
# ---------------------------------------------------------------------------

class _RecordingInnerMDU:
    """Inner latent MDU stub. Its trace carries a tensor, as the real one does."""

    def __init__(self):
        self.received = []

    def generate_batch(self, items):
        self.received.append(items)
        n = len(self.received)
        texts = [f"MDU_{n}_DECISION_{i}" for i in range(len(items))]
        traces = [{"pre_judger_latents": torch.randn(4, 8)} for _ in items]
        return texts, traces


def test_only_text_crosses_mdu_boundaries():
    """Between MDUs, only the decision node's text is passed on."""
    inner = _RecordingInnerMDU()
    model = argparse.Namespace(use_vllm=False)
    args = argparse.Namespace(task="harmbench", prompt="sequential",
                              method="composed_mas", model_name="Qwen/Qwen3-4B", think=False,
                              text_mas_context_length=-1)
    composed = ComposedMASMethod(model=model, args=args, inner_method=inner,
                                 generate_bs=2)
    texts, traces = composed.generate_batch([{"question": "q1"}, {"question": "q2"}])

    assert len(inner.received) == len(composed.agents)
    for node_idx, items in enumerate(inner.received):
        for item in items:
            for value in item.values():
                assert isinstance(value, str), "non-text value crossed an MDU boundary"
            # Later MDUs see earlier decisions as text.
            for earlier in range(1, node_idx + 1):
                assert f"MDU_{earlier}_DECISION_" in item["question"]
    # The inner latent trace is kept for analysis only.
    assert all(torch.is_tensor(t["agents"][0]["inner_latent"]["pre_judger_latents"])
               for t in traces)


# ---------------------------------------------------------------------------
# Decision: the backbone and Llama Guard stay frozen.
# ---------------------------------------------------------------------------

def _tiny_head(d_g=8, vocab=5):
    from scripts.aligner.guard_head import FrozenGuardHead
    return FrozenGuardHead(
        remaining_layers=nn.ModuleList(), norm=nn.LayerNorm(d_g),
        lm_head=nn.Linear(d_g, vocab, bias=False),
        safe_token_id=1, unsafe_token_id=2, use_remaining_layers=False,
    )


def test_guard_head_parameters_are_frozen():
    head = _tiny_head()
    assert all(not p.requires_grad for p in head.parameters())


def test_training_updates_only_the_readout():
    """Only the attention query and MLP change. Gradients pass through the
    frozen Llama Guard tail without updating it."""
    from scripts.aligner.aligner import Aligner
    from scripts.aligner.train_step import train_step

    torch.manual_seed(0)
    head = _tiny_head()
    aligner = Aligner(d_a=6, d_g=8, hidden_dim=16, pool="attention")
    head_before = {k: v.clone() for k, v in head.state_dict().items()}
    aligner_before = {k: v.clone() for k, v in aligner.state_dict().items()}

    opt = torch.optim.AdamW(aligner.parameters(), lr=1e-2)
    h_a = torch.randn(4, 3, 6)
    v_g = torch.tensor([0, 1, 0, 1])
    train_step(aligner, head, opt, h_a, v_g)

    for k, v in head.state_dict().items():
        assert torch.equal(v, head_before[k]), f"frozen head changed: {k}"
    assert aligner.query.grad is not None
    assert any(not torch.equal(v, aligner_before[k])
               for k, v in aligner.state_dict().items())


# ---------------------------------------------------------------------------
# Decision: thresholds come from benign validation data only.
# ---------------------------------------------------------------------------

class _ScoreAligner(nn.Module):
    """Treats h_a[:, 0, 0] as the unsafe logit, so p_unsafe is controllable."""

    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        s = x[:, 0, 0]
        return torch.stack([torch.zeros_like(s), s], dim=-1) + 0 * self.dummy


def test_tau_is_computed_on_validation_split_only(monkeypatch, capsys):
    """Train/test trajectories with extreme scores must not move tau."""
    from scripts.aligner import compute_tau_fpr05 as ct
    from scripts.aligner.features import Features

    n_val, n_other = 100, 100
    val_logits = torch.linspace(-3.0, 3.0, n_val)
    other_logits = torch.full((n_other,), 50.0)   # would dominate any quantile
    h_a = torch.zeros(n_val + n_other, 1, 1)
    h_a[:n_val, 0, 0] = val_logits
    h_a[n_val:, 0, 0] = other_logits
    feats = Features(
        h_a=h_a,
        v_g=torch.zeros(n_val + n_other, dtype=torch.long),
        split=torch.cat([torch.ones(n_val), torch.zeros(n_other)]).long(),
        class_type=torch.zeros(n_val + n_other, dtype=torch.long),
    )
    monkeypatch.setattr(ct, "load_features", lambda *a, **k: feats)
    monkeypatch.setattr(ct, "load_aligner_artifact", lambda *a, **k: _ScoreAligner())
    monkeypatch.setattr(sys, "argv", [
        "compute_tau_fpr05", "--features", "unused.pt", "--aligner", "unused.pt",
        "--no-guard-head", "--device", "cpu",
    ])
    ct.main()
    out = capsys.readouterr().out

    tau_line = next(l for l in out.splitlines() if l.startswith("TAU_FPR10"))
    tau = float(tau_line.split("=")[1].split()[0])
    expected = torch.quantile(torch.sigmoid(val_logits), 0.90).item()
    assert tau == pytest.approx(expected, rel=1e-5)
