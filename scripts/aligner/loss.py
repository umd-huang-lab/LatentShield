import torch
import torch.nn.functional as F


def distill_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the frozen head's verdict logits against the
    training label. This is the sole training signal for the aligner —
    an earlier variant added an MSE-against-h_g term (rep-only training
    reached val AUC 0.55, chance; combined and distill-only were nearly
    identical, so the MSE term was pure overhead and was removed)."""
    return F.cross_entropy(logits, target)
