import torch


def binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """AUROC via Mann-Whitney U statistic. Avoids sklearn dep."""
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    n_pos = pos_scores.numel()
    n_neg = neg_scores.numel()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = scores.argsort().argsort().float() + 1.0
    pos_rank_sum = ranks[labels == 1].sum().item()
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
