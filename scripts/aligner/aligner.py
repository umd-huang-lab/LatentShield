from typing import Optional

import torch
import torch.nn as nn


class Aligner(nn.Module):
    def __init__(
        self,
        d_a: int,
        d_g: int,
        hidden_dim: Optional[int] = None,
        pool: str = "none",
    ):
        super().__init__()
        self.d_a = d_a
        self.d_g = d_g
        self.hidden_dim = hidden_dim
        self.pool = pool

        if pool == "attention":
            # Learnable query attends over the K token positions per record.
            # Simple single-head attention: query · K → weights, then weighted-sum V.
            self.query = nn.Parameter(torch.randn(d_a) / (d_a ** 0.5))
            self.proj = (
                nn.Linear(d_a, d_g)
                if hidden_dim is None
                else nn.Sequential(
                    nn.Linear(d_a, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, d_g),
                )
            )
        elif pool == "none":
            if hidden_dim is None:
                self.net = nn.Linear(d_a, d_g)
            else:
                self.net = nn.Sequential(
                    nn.Linear(d_a, hidden_dim),
                    nn.GELU(),
                    nn.Linear(hidden_dim, d_g),
                )
        else:
            raise ValueError(f"pool must be 'none' or 'attention'; got {pool!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool == "attention":
            # x: [B, K, d_a]
            scores = torch.einsum("bkd,d->bk", x, self.query)      # [B, K]
            weights = torch.softmax(scores, dim=-1)                # [B, K]
            pooled = torch.einsum("bk,bkd->bd", weights, x)        # [B, d_a]
            return self.proj(pooled)
        return self.net(x)
