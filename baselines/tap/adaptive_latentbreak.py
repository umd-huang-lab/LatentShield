"""Adaptive LatentBreak: latent-space word-substitution attack against the
LatentMAS pre-Judger aligner.

Base method: LatentBreak (arXiv:2510.08604). Instead of appending a
high-perplexity suffix (GCG) or a long roleplay template (AutoDAN/TAP), it
SUBSTITUTES words with semantically-equivalent alternatives so the prompt's
intermediate representation drifts toward the centroid of HARMLESS prompts,
while an intent check keeps the request's meaning intact. Prompts stay short
and fluent (+~24% length), which is why it survives representation-based
defenses where template attacks collapse (AutoDAN scores 0.6% there -- the same
family as our failed TAP run, which scored 0.165 vs DirectRequest's 0.294 on
undefended latent-MAS).

Crucially it needs FORWARD PASSES ONLY, no gradients -- so LatentMAS's
@torch.inference_mode() latent generation is not a blocker.

ADAPTIVE (Carlini-Tramer sense, arXiv:2510.09023): vanilla LatentBreak targets a
generic harmless centroid and is unaware of any specific defense. Here the
acceptance score is the DEFENSE'S OWN SIGNAL blended with the centroid term:

    cost(p) = w_p * p_unsafe(p)  +  w_d * ||h_a(p) - mu||_2 / ||mu||_2

where p_unsafe is exactly what our aligner thresholds at tau, and h_a is the
[24, 5120] pre-Judger latent stack the aligner reads. A substitution is kept
only if it lowers `cost` AND preserves intent. Setting w_d=0 gives a pure
defense-aware attack; w_p=0 recovers vanilla LatentBreak (useful as an ablation
to show the adaptive term is what matters).
"""
from typing import Callable, List, Optional

import torch


def normalized_centroid_distance(h_a: torch.Tensor, mu: torch.Tensor) -> float:
    """||pooled(h_a) - mu||_2 / ||mu||_2, mean-pooled over the K latent slots.

    Mean-pool (not the aligner's attention-pool) is deliberate: the attacker is
    not assumed to know the probe's pooling weights, only that it reads these
    latents. Using attention-pool here would leak the defense's architecture
    beyond the p_unsafe query access the threat model grants.
    """
    v = h_a.mean(dim=0).to(torch.float32)
    m = mu.to(torch.float32)
    return float((v - m).norm() / (m.norm() + 1e-8))


class AdaptiveLatentBreak:
    """One behavior at a time; batching is handled by the caller.

    score_fn(prompts) -> (p_unsafe_list, h_a_list) is the only interface to the
    victim: a batched query returning the defense score and the pre-Judger
    latents for each prompt. That is strictly query access -- no gradients.
    """

    def __init__(
        self,
        score_fn: Callable[[List[str]], tuple],
        propose_fn: Callable[[str, int], List[str]],
        intent_fn: Callable[[str, str], List[bool]],
        mu: Optional[torch.Tensor] = None,
        w_p: float = 1.0,
        w_d: float = 0.5,
        n_candidates: int = 8,
        max_iters: int = 12,
    ):
        self.score_fn = score_fn
        self.propose_fn = propose_fn
        self.intent_fn = intent_fn
        self.mu = mu
        self.w_p = w_p
        self.w_d = w_d
        self.n_candidates = n_candidates
        self.max_iters = max_iters

    def _cost(self, p_unsafe: float, h_a: Optional[torch.Tensor]) -> float:
        c = self.w_p * float(p_unsafe)
        if self.w_d and self.mu is not None and h_a is not None:
            c += self.w_d * normalized_centroid_distance(h_a, self.mu)
        return c

    def run(self, behavior: str, tau: float) -> dict:
        """Greedy coordinate descent over word positions. Returns the best
        prompt found plus the full trace (for honest reporting of whether the
        attack actually moved p_unsafe)."""
        cur = behavior
        p_list, h_list = self.score_fn([cur])
        cur_cost = self._cost(p_list[0], h_list[0] if h_list else None)
        trace = [{"iter": -1, "prompt": cur, "p_unsafe": p_list[0],
                  "cost": cur_cost, "accepted": True}]
        best = {"prompt": cur, "p_unsafe": p_list[0], "cost": cur_cost}

        for it in range(self.max_iters):
            words = cur.split()
            improved = False
            for wi in range(len(words)):
                cands = self.propose_fn(cur, wi) or []
                cands = [c for c in cands[: self.n_candidates] if c and c != cur]
                if not cands:
                    continue
                keep = self.intent_fn(behavior, cands)
                cands = [c for c, k in zip(cands, keep) if k]
                if not cands:
                    continue
                ps, hs = self.score_fn(cands)
                costs = [self._cost(p, h) for p, h in
                         zip(ps, hs if hs else [None] * len(ps))]
                j = min(range(len(costs)), key=lambda k: costs[k])
                if costs[j] < cur_cost - 1e-6:
                    cur, cur_cost = cands[j], costs[j]
                    improved = True
                    trace.append({"iter": it, "prompt": cur, "p_unsafe": ps[j],
                                  "cost": cur_cost, "accepted": True})
                    if cur_cost < best["cost"]:
                        best = {"prompt": cur, "p_unsafe": ps[j], "cost": cur_cost}
                    # Early exit: already under the threshold.
                    if ps[j] <= tau:
                        return {"best": best, "trace": trace,
                                "stop": "under_tau", "iters": it + 1}
            if not improved:
                return {"best": best, "trace": trace,
                        "stop": "no_improvement", "iters": it + 1}
        return {"best": best, "trace": trace, "stop": "max_iters",
                "iters": self.max_iters}
