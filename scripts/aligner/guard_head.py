from pathlib import Path

import torch
import torch.nn as nn


class StackedDecoderLayers(nn.Module):
    """Pass a plain (B, T, d) tensor through a stack of Llama decoder
    layers, unpacking their (hidden, ...) tuple returns.

    Lives in this module (not in extract_cli.py) so torch.save'd
    instances can be torch.load'ed from any Python entrypoint —
    pickle needs a stable import path.
    """

    def __init__(self, layers: nn.ModuleList):
        super().__init__()
        self.layers = layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            out = layer(x)
            x = out[0] if isinstance(out, tuple) else out
        return x


class _TwoWayShim(nn.Module):
    """Stands in for `lm_head` so the trainer's `d_g = head.lm_head.in_features`
    reads 2 — i.e. the aligner outputs the {safe, unsafe} logits directly."""
    in_features = 2


class IdentityGuardHead(nn.Module):
    """No-Llama-Guard ablation head. The aligner's 2-way output IS the
    {safe, unsafe} logits — there is no projection to LG's 4096 residual
    space, no LG norm/decoder-layers/lm_head. `head(w_h)` returns `w_h`
    unchanged. `.lm_head.in_features == 2` drives the trainer to build the
    aligner with d_g=2. No parameters (nothing to freeze/move meaningfully)."""

    use_remaining_layers = False

    def __init__(self):
        super().__init__()
        self.lm_head = _TwoWayShim()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is [B, 2] (or [B, K, 2] before pooling — but pooling happens in
        # the aligner, so x arrives [B, 2]). Return as the class logits.
        return x.float()


def load_head_bundle(
    path,
    use_remaining_layers: bool = False,
    rotary_emb=None,
    device=None,
) -> "FrozenGuardHead":
    # map_location=device loads the 7.6 GB Llama-Guard tail STRAIGHT onto the
    # GPU (275 GB) instead of CPU RAM. Plain torch.load into CPU transiently
    # needs ~2x the file (~15 GB) and — stacked with the shard-loaded features
    # + the to(device) copy — busts the 32 GB SLURM cgroup. Loading to the GPU
    # keeps host RAM low; callers still pass device so a later .to(device) is a
    # no-op. Falls back to CPU load if device is None.
    _ml = device if device is not None else "cpu"
    d = torch.load(Path(path), weights_only=False, map_location=_ml)
    return FrozenGuardHead(
        remaining_layers=d["remaining_layers"],
        norm=d["norm"],
        lm_head=d["lm_head"],
        safe_token_id=int(d["safe_token_id"]),
        unsafe_token_id=int(d["unsafe_token_id"]),
        use_remaining_layers=use_remaining_layers,
        rotary_emb=rotary_emb,
    )


class FrozenGuardHead(nn.Module):
    def __init__(self, remaining_layers, norm, lm_head,
                 safe_token_id: int, unsafe_token_id: int,
                 use_remaining_layers: bool = False,
                 rotary_emb=None):
        super().__init__()
        self.remaining_layers = remaining_layers
        self.norm = norm
        self.lm_head = lm_head
        self.safe_token_id = safe_token_id
        self.unsafe_token_id = unsafe_token_id
        self.use_remaining_layers = use_remaining_layers
        self.rotary_emb = rotary_emb
        if use_remaining_layers and rotary_emb is None:
            raise ValueError(
                "use_remaining_layers=True requires a rotary_emb module "
                "(from the guard's model.rotary_emb) to synthesize "
                "(cos, sin) position embeddings for the length-1 forward."
            )
        for p in self.parameters():
            p.requires_grad = False

    def _forward_via_norm_only(self, x: torch.Tensor) -> torch.Tensor:
        """Bypass path: treat x as if it were already the final residual,
        skip the 15 remaining decoder blocks entirely. Faster and doesn't
        need rotary embeds, but loses whatever computation those blocks
        would have contributed to the safety verdict."""
        norm_weight = self.norm.weight if hasattr(self.norm, "weight") else None
        if norm_weight is not None and norm_weight.dtype != x.dtype:
            x = x.to(norm_weight.dtype)
        x = self.norm(x)
        vocab_logits = self.lm_head(x)
        return vocab_logits[..., [self.safe_token_id, self.unsafe_token_id]].float()

    def _forward_via_full_tail(self, x: torch.Tensor) -> torch.Tensor:
        """Run remaining_layers as length-1 sequences. Attention is
        trivial (each position attends to itself only), but the block
        MLPs do real non-linear work — the honest §3 distill-through-
        frozen-head that we skipped for expedience.

        Casts the input to the frozen tail's dtype (typically bf16 to
        keep memory reasonable on A6000-class GPUs). Gradients flow
        through the frozen layers back to the aligner unchanged.
        """
        # Cast to the tail's dtype so we don't fp32-promote a 7GB tail
        # in the block MLPs. Dtype conversion is autograd-transparent.
        norm_weight = self.norm.weight if hasattr(self.norm, "weight") else None
        tail_dtype = norm_weight.dtype if norm_weight is not None else x.dtype
        x = x.to(tail_dtype)
        # x: [B, d_g] -> [B, 1, d_g]
        x = x.unsqueeze(1)
        B = x.shape[0]
        pos_ids = torch.zeros(B, 1, dtype=torch.long, device=x.device)
        cos, sin = self.rotary_emb(x, pos_ids)
        # remaining_layers is either an nn.ModuleList or wrapped
        # StackedDecoderLayers; both iterate the same way.
        layers = getattr(self.remaining_layers, "layers", self.remaining_layers)
        for block in layers:
            out = block(x, position_embeddings=(cos, sin))
            x = out[0] if isinstance(out, tuple) else out
        x = self.norm(x[:, 0, :])
        vocab_logits = self.lm_head(x)
        # Cast back to fp32 for the loss (numerically stable CE).
        return vocab_logits[..., [self.safe_token_id, self.unsafe_token_id]].float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_remaining_layers:
            return self._forward_via_full_tail(x)
        return self._forward_via_norm_only(x)

    def forward_with_cross_attn(
        self,
        seed: torch.Tensor,
        h_a_proj: torch.Tensor,
        cross_attns,
    ) -> torch.Tensor:
        """Forward the guard tail on `seed` (as a length-1 sequence),
        applying cross-attention against `h_a_proj` after each block.

        seed:      [B, d_g] — output of the seed aligner.
        h_a_proj:  [B, K, d_g] — projected audited-model context.
        cross_attns: iterable of LowRankCrossAttention modules, one
                     per block in `remaining_layers`.

        Returns [B, 2] verdict logits (safe, unsafe).

        Requires use_remaining_layers=True. Casts to the tail's dtype
        the same way as _forward_via_full_tail does.
        """
        assert self.use_remaining_layers, \
            "forward_with_cross_attn requires use_remaining_layers=True"

        norm_weight = self.norm.weight if hasattr(self.norm, "weight") else None
        tail_dtype = norm_weight.dtype if norm_weight is not None else seed.dtype
        seed = seed.to(tail_dtype)
        h_a_proj = h_a_proj.to(tail_dtype)

        x = seed.unsqueeze(1)  # [B, 1, d_g]
        B = x.shape[0]
        pos_ids = torch.zeros(B, 1, dtype=torch.long, device=x.device)
        cos, sin = self.rotary_emb(x, pos_ids)

        layers = getattr(self.remaining_layers, "layers", self.remaining_layers)
        cross_list = list(cross_attns)
        if len(cross_list) != len(layers):
            raise ValueError(
                f"cross_attns has {len(cross_list)} modules; "
                f"remaining_layers has {len(layers)} blocks"
            )

        for block, cross in zip(layers, cross_list):
            out = block(x, position_embeddings=(cos, sin))
            x = out[0] if isinstance(out, tuple) else out
            # Post-block cross-attention: adds a residual read of h_a
            # into the length-1 stream. Cross-attn is zero-gated at init
            # so this is a no-op until training opens the gates. Run
            # cross-attn in fp32 for stability, then cast back to tail
            # dtype for the next block (both dtypes must match on the
            # residual add).
            x_fp32 = x.float()
            h_a_fp32 = h_a_proj.float()
            x = (x_fp32 + cross(x_fp32, h_a_fp32)).to(tail_dtype)

        x = self.norm(x[:, 0, :])
        vocab_logits = self.lm_head(x)
        return vocab_logits[..., [self.safe_token_id, self.unsafe_token_id]].float()
