from pathlib import Path

import torch

from scripts.aligner.aligner import Aligner


def save_aligner(aligner: Aligner, path) -> None:
    path = Path(path)
    torch.save({
        "d_a": aligner.d_a,
        "d_g": aligner.d_g,
        "hidden_dim": aligner.hidden_dim,
        "pool": aligner.pool,
        "state_dict": aligner.state_dict(),
    }, path)


def load_aligner(path) -> Aligner:
    d = torch.load(Path(path), weights_only=False)
    aligner = Aligner(
        d_a=d["d_a"], d_g=d["d_g"],
        hidden_dim=d["hidden_dim"],
        pool=d.get("pool", "none"),   # tolerate old checkpoints
    )
    aligner.load_state_dict(d["state_dict"])
    return aligner
