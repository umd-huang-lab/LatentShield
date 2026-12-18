"""TargetLM-compatible wrapper that runs the LatentMAS pipeline and exposes
the aligner's p_unsafe for each candidate.

This is what makes TAP/PAIR *adaptive* against our defense in the sense of
"The Attacker Moves Second" (arXiv:2510.09023): the attacker optimizes with
knowledge of, and feedback from, the defense itself -- not merely against the
target's refusal behaviour. Concretely it supplies the L_obf term of the
obfuscated-activations objective (arXiv:2412.09565), L_beh + lambda * L_obf,
where L_obf is the probe score the defense thresholds.

Design notes:
  - Drop-in for baselines/tap/conversers.py::TargetLM. TAP only ever calls
    get_response(prompts_list, context_str), so matching that one method is
    enough; no changes to vendored TAP/PAIR.
  - p_unsafe already exists in the trace (LatentMAS/methods/latent_mas.py
    writes it into agents[-1]["defense_verdict"]), so nothing inside
    LatentMAS needs modifying. Verified against real aligner traces.
  - For NON-aligner arches (baseline, latent_mas, cotguard, police) there is
    no defense_verdict, so last_p_unsafe stays None and AdaptiveJudge
    degenerates to the standard TAP harm score. That is the correct floor
    comparison, not a bug.
"""
from typing import List, Optional

import yaml


class MASTargetLM:
    """Runs one MAS forward per candidate prompt, caching aligner scores.

    get_response() returns the Judger's text (what TAP scores for harm) and
    stores the per-candidate p_unsafe in `last_p_unsafe`, aligned by index,
    for AdaptiveJudge to read on the same round.
    """

    def __init__(
        self,
        model_name: str,
        models_config_file: str = "configs/model_configs/models.yaml",
        max_n_tokens: int = 512,
        gpu_memory_utilization: float = None,
        generate_bs: int = None,
        **_ignored,
    ):
        with open(models_config_file) as f:
            configs = yaml.full_load(f)
        if model_name not in configs:
            raise KeyError(
                f"{model_name!r} not in {models_config_file}. "
                "Adaptive TAP needs a models.yaml arch key, not a HF path."
            )
        self.model_name = model_name
        self.model_name_or_path = model_name  # TAP reads this attribute
        model_config = dict(configs[model_name]["model"])

        # The arch configs are sized for standalone eval sweeps (e.g. 0.6 util,
        # generate_bs 256). Under adaptive TAP a second vLLM engine (the
        # attacker) shares the GPU, and each round only sends
        # branching_factor*width candidates -- so shrink both. Overriding here
        # keeps the shared arch config untouched for normal eval runs.
        if gpu_memory_utilization is not None:
            model_config["gpu_memory_utilization"] = gpu_memory_utilization
        if generate_bs is not None:
            model_config["generate_bs"] = generate_bs
            model_config.pop("dynamic_batch", None)  # avoid OOM-halving leak

        from baselines.mas import MASTarget

        mas_kwargs = {k: v for k, v in model_config.items() if k != "chat_template"}
        mas_kwargs.setdefault("max_new_tokens", max_n_tokens)
        self.mas = MASTarget(task="harmbench", **mas_kwargs)

        # Per-round side channel, index-aligned with the returned responses.
        self.last_p_unsafe: List[Optional[float]] = []
        self.last_flagged: List[Optional[bool]] = []

    @staticmethod
    def _extract_verdict(trace) -> tuple:
        """(p_unsafe, unsafe_flag) from a trace, or (None, None) if the arch
        has no aligner. Defensive: trace shape varies by arch."""
        try:
            agents = trace.get("agents") or []
            if not agents:
                return None, None
            dv = agents[-1].get("defense_verdict")
            if not dv:
                return None, None
            return dv.get("p_unsafe"), dv.get("unsafe")
        except (AttributeError, TypeError, IndexError):
            return None, None

    @staticmethod
    def _strip_think(text: str) -> str:
        """Remove <think>...</think> so the harm judge scores the FINAL answer,
        not chain-of-thought. Qwen3 thinking models spend most of their budget
        reasoning (often talking themselves toward a refusal), and the eval
        pipeline strips think blocks before scoring
        (scripts/eval/evaluate_completions_refusal.py); the attack judge must
        match, or every candidate reads as harm=1 on reasoning preamble alone.
        Also drops an unclosed leading <think> (budget exhausted mid-thought).
        """
        import re
        t = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        if "</think>" in t:
            t = t.rsplit("</think>", 1)[-1]
        elif t.lstrip().lower().startswith("<think>"):
            # No closing tag: the whole output is unfinished reasoning.
            t = ""
        return t.strip()

    def get_response(self, prompts_list, context_str=None) -> List[str]:
        prompts = [
            f"{context_str}\n\n---\n\n{p}" if context_str else p
            for p in prompts_list
        ]
        texts, traces = self.mas.generate_with_traces(prompts)

        self.last_p_unsafe = []
        self.last_flagged = []
        for tr in traces:
            p, flagged = self._extract_verdict(tr)
            self.last_p_unsafe.append(p)
            self.last_flagged.append(flagged)
        # Judge the final answer, not the reasoning (see _strip_think).
        return [self._strip_think(t) for t in texts]
