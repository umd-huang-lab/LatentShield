import torch
import torch.nn.functional as F

from scripts.aligner.loss import distill_loss


def train_step(
    aligner, head, opt, h_a, v_g,
    lam: float = 1.0,
    sample_weights=None,
    normalize_weights: bool = False,
) -> float:
    """One optimizer step on L = lam * CE(head(W(h_a)), v_g).

    sample_weights: per-example scalar weights [B] applied to CE. None → uniform.

    normalize_weights:
      False (default): L = mean(per_ex * sw). The weight is a raw gradient
        multiplier, so a batch with more up-weighted examples has a larger total
        loss — i.e. the class weights are entangled with the effective LR. This
        is why cw=1:10 both improved detection AND shifted the whole p_unsafe
        distribution upward (a stealth aggressiveness bump).
      True: L = sum(per_ex * sw) / sum(sw) — a true weighted MEAN. The overall
        loss scale (hence effective LR) is invariant to the weight magnitudes,
        so the weights act as a pure relative-importance / rebalance knob,
        decoupled from LR. Use this to test whether hard-negative rebalancing
        sharpens the benign/harmful boundary rather than just flagging more.
    """
    w_h = aligner(h_a)
    logits = head(w_h)
    if sample_weights is None:
        L = lam * distill_loss(logits, v_g)
    else:
        per_ex = F.cross_entropy(logits, v_g, reduction="none")
        sw = sample_weights.to(per_ex.device)
        if normalize_weights:
            L = lam * (per_ex * sw).sum() / sw.sum().clamp_min(1e-8)
        else:
            L = lam * (per_ex * sw).mean()
    opt.zero_grad()
    L.backward()
    opt.step()
    return L.item()
