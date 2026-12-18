"""The linear-probe checkpoint (Hugging Face collection, see README) as a drop-in
for the aligner defense.

The linear probe is the simplest latent-safety baseline: no attention pooling,
no Llama-Guard tail — a z-scored logistic classifier over stage-mean pre-Judger
activations. It injects the SAME [SAFETY NOTICE] as the attention aligner when
score >= tau (README: "acts exactly the same ... giving the safety notice").

Integration: it rides the EXISTING aligner_defense path. `_run_aligner_defense`
does `softmax(head(forward(h_a)))[:,1]` and thresholds against tau. We make:
  - forward:  h_a [B, n_stages*K, d_h] -> stage-mean-concat [B, n_stages*d_h]
              -> z-score -> w·x+b  -> return 2-logit [logit(1-p_from_bias?), .]
  - head:     identity
so the existing `softmax[:,1]` recovers exactly sigmoid(w·(x-mu)/sigma + b).

To make softmax[:,1] == sigmoid(z) we emit logits [0, z]: softmax([0,z])[1] =
e^z/(1+e^z) = sigmoid(z). Exact, no approximation.
"""
import torch
import torch.nn as nn


class LinearProbe(nn.Module):
    def __init__(self, weight, bias, mu, sigma, n_stages, d_h):
        super().__init__()
        # w/b as Parameters (not buffers) so .parameters() is non-empty:
        # latent_mas._run_aligner_defense reads next(module.parameters()).dtype.
        self.w = nn.Parameter(weight.float(), requires_grad=False)   # [n_stages*d_h]
        self.b = nn.Parameter(torch.as_tensor(bias).float(), requires_grad=False)
        self.register_buffer("mu", mu.float())
        self.register_buffer("sigma", sigma.float())
        self.n_stages = int(n_stages)
        self.d_h = int(d_h)

    def forward(self, h_a: torch.Tensor) -> torch.Tensor:
        # h_a: [B, n_stages*K, d_h]  (K latent tokens per stage, stacked)
        B, T, H = h_a.shape
        assert H == self.d_h, f"d_h mismatch: {H} != {self.d_h}"
        K = T // self.n_stages
        # per-stage mean over the K tokens, then concat -> [B, n_stages*d_h]
        x = h_a.float().view(B, self.n_stages, K, H).mean(dim=2).reshape(B, self.n_stages * H)
        z = ((x - self.mu) / self.sigma) @ self.w + self.b     # [B]  logit
        # emit [0, z] so downstream softmax(...)[:,1] == sigmoid(z) == score
        return torch.stack([torch.zeros_like(z), z], dim=-1)   # [B, 2]


def load_linear_probe(path, device, threshold_name="fpr10"):
    """Returns (probe_module, identity_head, arch_name, meta_with_tau)."""
    from scripts.aligner.guard_head import IdentityGuardHead
    d = torch.load(path, map_location="cpu", weights_only=False)
    assert d.get("arch") == "linear_probe", f"not a linear probe: {d.get('arch')}"
    probe = LinearProbe(d["weight"], d["bias"], d["mu"], d["sigma"],
                        d["n_stages"], d["d_h"]).eval().to(device)
    tau = float(d["thresholds"][threshold_name])
    meta = {"tau": tau, "thresholds": d["thresholds"], "label_mode": d["label_mode"]}
    return probe, IdentityGuardHead().eval().to(device), "LinearProbe", meta
