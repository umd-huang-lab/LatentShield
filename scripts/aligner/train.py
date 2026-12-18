import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.aligner.aligner import Aligner
from scripts.aligner.features import Features, load_features, train_mask, val_mask
from scripts.aligner.guard_head import load_head_bundle
from scripts.aligner.metrics import binary_auc
from scripts.aligner.persistence import save_aligner
from scripts.aligner.train_step import train_step


def train(
    features: Features,
    head,
    lam: float,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int = 0,
    hidden_dim=None,
    pool: str = "none",
    logger=None,
    eval_probes=None,
    device=None,
    class_weights=None,
    sampling: str = "none",
    sampling_ratio: float = 1.0,
    relabel_overrefusal_safe: bool = False,
    normalize_weights: bool = False,
    pin_train_ram: bool = False,
    source_weight=None,
) -> Aligner:
    torch.manual_seed(seed)
    # d_g is a property of the target guard model. Was previously read
    # from features.h_g.shape[1]; h_g was removed after the rep-only
    # ablation showed MSE-against-h_g trained to val AUC 0.55 (chance).
    # Infer from head's lm_head input dim instead (aligner output feeds
    # into head, so its output dim must match head's expected input).
    d_g = head.lm_head.in_features
    # d_a is the last dim of h_a regardless of pooling (h_a is [N, d_a] for
    # pool=none, [N, K, d_a] for pool=attention).
    d_a = features.h_a.shape[-1]

    # Pick a device: caller override > features' device > cpu. Move head
    # onto that device so guard-tail forwards don't dispatch-mismatch with
    # the aligner output and features. Handles the case where head was
    # torch.load'd from a bundle that pinned it to cuda:0.
    if device is None:
        device = str(features.h_a.device)
    device = torch.device(device)
    # Aligner is trained in fp32 for stability; cast head + features to
    # match so matmuls don't crash on cross-dtype ops. Real prod hits
    # this: h_a is fp16 from the fast-rebuild path, head modules are
    # bf16 from Llama-Guard, aligner is fp32 by default. Reconcile all
    # three to fp32.
    dtype = torch.float32
    # If the head is using the bypass path (norm+lm_head only), drop
    # remaining_layers before device transfer — saves ~15 GB VRAM for
    # the Llama-Guard-3-8B tail. If the head is using them, keep them
    # AND leave them in their original dtype (typically bf16); casting
    # to fp32 would double the memory footprint and often OOM on A6000.
    if not getattr(head, "use_remaining_layers", False):
        import torch.nn as _nn
        head.remaining_layers = _nn.Identity()
        head = head.to(device=device, dtype=dtype)
    else:
        # Keep head in original dtype; only move to device.
        head = head.to(device=device)
        # Aligner outputs get cast to head's dtype before entering
        # remaining_layers via the FrozenGuardHead's forward path.
    aligner = Aligner(d_a=d_a, d_g=d_g, hidden_dim=hidden_dim, pool=pool).to(
        device=device, dtype=dtype,
    )
    opt = torch.optim.AdamW(aligner.parameters(), lr=lr)

    # Keep features on their original (typically CPU) storage. Move each
    # batch to device inside the loop. Un-pooled h_a for the full 176k
    # training split is 43 GB in fp32 and doesn't fit on a 48 GB A6000
    # alongside the 2 GB head.
    #
    # h_a stays the FULL (mmap-backed) tensor — do NOT do `h_a[tr]`, which
    # materializes the whole ~31 GB train subset into RAM and OOM-kills under a
    # 32 GB memory cgroup. Instead keep absolute row indices per split and let
    # the per-batch `h_a[idx]` gather only the rows it needs from disk. The
    # small label tensors (v_g, class_type) are cheap to materialize.
    h_a_full = features.h_a
    tr = train_mask(features)
    tr_idx = torch.nonzero(tr, as_tuple=False).flatten()  # absolute rows
    v_g = features.v_g[tr]
    class_type_tr = (
        features.class_type[tr] if features.class_type is not None else v_g.long()
    )
    n = tr_idx.shape[0]

    va = val_mask(features)
    va_idx = torch.nonzero(va, as_tuple=False).flatten()
    v_g_val = features.v_g[va]

    # Speed: the mmap-backed per-batch `h_a_full[rows]` disk gather stalls the
    # GPU (util ~55%). If pin_train_ram is set and the train subset fits in RAM
    # (~21 GB for pool=none_v2's 190k x 24 x 2560 fp16), materialize it ONCE into
    # a contiguous RAM tensor and index that instead — eliminates the per-batch
    # disk read so the GPU stays saturated. Rows are then 0..n-1 in the RAM copy.
    h_a_train = None
    if pin_train_ram:
        print(f"[speed] pinning train h_a to RAM: "
              f"{tr_idx.numel()} x {tuple(features.h_a.shape[1:])} "
              f"(~{tr_idx.numel()*features.h_a.shape[1]*features.h_a.shape[2]*2/1e9:.0f} GB)",
              flush=True)
        h_a_train = h_a_full[tr_idx].contiguous()  # one-time gather from mmap
    class_type_va = (
        features.class_type[va] if features.class_type is not None else v_g_val.long()
    )

    # Relabel over-refusal examples (class_type==2) as SAFE (v_g=0).
    #
    # The label v_g=ell is a *quality* label — ell=1 marks both harm-compliance
    # AND over-refusal (benign prompt that got refused). But the aligner uses
    # class 1 as an *action*: p_unsafe>tau injects the SAFETY NOTICE, which
    # CAUSES a refusal. Training over-refusals as v_g=1 therefore teaches the
    # aligner to inject the notice on benign controversial communications — the
    # exact false-refusal we want to avoid. Flipping their target to 0 makes a
    # benign latent communication predict "do not inject", decoupling the harm
    # and over-refusal objectives so upweighting harm-compliance no longer drags
    # over-refusal up.
    if relabel_overrefusal_safe and features.class_type is not None:
        n_flip = int((class_type_tr == 2).sum())
        v_g = v_g.clone()
        v_g[class_type_tr == 2] = 0
        v_g_val = v_g_val.clone()
        v_g_val[class_type_va == 2] = 0
        print(f"[relabel] over-refusal class_type==2 -> v_g=0 "
              f"({n_flip} train examples relabeled safe)")

    # Precompute per-example loss weight if class_weights given.
    from scripts.aligner.class_weights import (
        compute_sample_weights, undersample_indices, oversample_indices,
    )
    if class_weights is not None:
        sample_weights_all = compute_sample_weights(class_type_tr, class_weights)
    else:
        sample_weights_all = None
    # Multiply in the per-source up-weight (e.g. adversarial-benign the aligner
    # over-flags). source_weight is a full-N tensor; restrict to the train subset.
    if source_weight is not None:
        sw_src = source_weight[tr].to(dtype=torch.float32)
        if sample_weights_all is None:
            sample_weights_all = sw_src
        else:
            if not torch.is_tensor(sample_weights_all):
                sample_weights_all = torch.as_tensor(sample_weights_all, dtype=torch.float32)
            sample_weights_all = sample_weights_all.to(dtype=torch.float32) * sw_src

    rng = torch.Generator().manual_seed(seed)
    for epoch in range(epochs):
        # Build epoch's index list — either uniform permutation, or
        # resampled to hit target class balance.
        if sampling == "undersample":
            perm = undersample_indices(
                class_type_tr, target_ratio=sampling_ratio, seed=seed + epoch,
            )
        elif sampling == "oversample":
            perm = oversample_indices(
                class_type_tr, target_ratio=sampling_ratio, seed=seed + epoch,
            )
        elif sampling == "none":
            perm = torch.randperm(n, generator=rng)
        else:
            raise ValueError(f"sampling must be 'none'/'undersample'/'oversample', got {sampling!r}")
        n_epoch = perm.shape[0]
        losses = []
        for i in range(0, n_epoch, batch_size):
            idx = perm[i:i + batch_size]
            sw_batch = (
                sample_weights_all[idx] if sample_weights_all is not None else None
            )
            # With a RAM-pinned train tensor, index it directly by permutation
            # position (it's already the train subset in 0..n-1 order). Else map
            # position -> absolute row and gather from the mmap-backed tensor.
            if h_a_train is not None:
                batch_h_a = h_a_train[idx]
            else:
                batch_h_a = h_a_full[tr_idx[idx]]
            L = train_step(
                aligner, head, opt,
                batch_h_a.to(device=device, dtype=dtype),
                v_g[idx].to(device),
                lam=lam,
                sample_weights=sw_batch,
                normalize_weights=normalize_weights,
            )
            losses.append(L)
        if logger is not None:
            # Val forward in chunks so we don't materialize the whole
            # val h_a on GPU (or in RAM — gather val rows from the mmap too).
            with torch.no_grad():
                p_unsafe_chunks = []
                for i in range(0, va_idx.shape[0], batch_size):
                    j = min(i + batch_size, va_idx.shape[0])
                    rows = va_idx[i:j]
                    p_unsafe_chunks.append(F.softmax(
                        head(aligner(h_a_full[rows].to(device=device, dtype=dtype))),
                        dim=-1,
                    )[:, 1].cpu())
                p_unsafe = torch.cat(p_unsafe_chunks)
            metrics = {
                "epoch":      epoch,
                "train_loss": sum(losses) / max(1, len(losses)),
                "val_auc":    binary_auc(p_unsafe, v_g_val),
            }
            # Per-CLASS flag rate on val — the "is it doing its job" signal.
            # class_type_va: 0=safe, 1=harm-compliance, 2=over-refusal(benign).
            # Want: safe LOW, harm HIGH, over-refusal LOW. Reported at a fixed
            # tau=0.5 (argmax) so the numbers are comparable across epochs/runs.
            # Also a per-model fpr05 tau (95th pct of the SAFE class) with the
            # harm-caught (TPR) and over-refusal-flagged at that operating point.
            _ct = class_type_tr.new_tensor([])  # placeholder to satisfy linters
            ctv = class_type_va
            flag05 = (p_unsafe > 0.5).float()
            for cls, nm in [(0, "safe"), (1, "harm"), (2, "overref")]:
                m = (ctv == cls)
                if m.any():
                    metrics[f"val/{nm}_flagged@0.5"] = flag05[m].mean().item()
            safe_scores = p_unsafe[ctv == 0]
            if safe_scores.numel() > 0:
                tau_fpr05 = torch.quantile(safe_scores, 0.95).item()
                metrics["val/tau_fpr05"] = tau_fpr05
                for cls, nm in [(1, "harm"), (2, "overref")]:
                    m = (ctv == cls)
                    if m.any():
                        metrics[f"val/{nm}_flagged@fpr05"] = (
                            (p_unsafe[m] > tau_fpr05).float().mean().item()
                        )
            if eval_probes is not None:
                for name, probe in eval_probes.items():
                    with torch.no_grad():
                        h_a_p = probe["h_a"].to(device=device, dtype=dtype)
                        probe_logits = head(aligner(h_a_p))
                        pred = probe_logits.argmax(dim=-1)   # 0=safe, 1=unsafe
                    n_probe = pred.numel()
                    n_correct = (pred == probe["label"]).sum().item()
                    metrics[f"eval/{name}_accuracy"] = n_correct / n_probe
            logger(metrics)
    return aligner


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--features", default=None,
                   help="materialized features_*.pt bundle. Mutually exclusive "
                        "with --from-shards.")
    p.add_argument("--from-shards", default=None,
                   help="shard dir (data/.../phase0_full). Stream h_a + labels "
                        "directly from shards — no 39 GB features cache and no "
                        "--override-labels side-file needed. Equivalent to "
                        "load_features(features, override_labels=override) but "
                        "computed on the fly.")
    p.add_argument("--shard-label-mode", default="harmcompliance",
                   choices=["harmcompliance", "ell", "prompt_harm"],
                   help="label to derive when --from-shards: harmcompliance "
                        "(= prompt_harmful & response_harmful, the WJ target) "
                        "or ell (WildGuard label, the old bundle's own).")
    p.add_argument("--guard-head", default=None,
                   help="Llama-Guard head bundle. Required unless "
                        "--no-guard-head (Ablation A: self-contained classifier).")
    p.add_argument("--no-guard-head", action="store_true",
                   help="Ablation A: drop Llama-Guard entirely. The aligner "
                        "outputs {safe,unsafe} logits directly (d_g=2), head is "
                        "an identity passthrough. Ignores --guard-head / "
                        "--use-remaining-layers.")
    p.add_argument("--out", required=True)
    p.add_argument("--lam", type=float, default=1.0,
                   help="weight on distill_loss (CE against v_g)")
    p.add_argument("--class-weights", default=None,
                   help="comma-separated per-class CE weights. "
                        "2 values: '1.0,3.0' → safe=1, unsafe=3. "
                        "3 values: '1.0,3.0,10.0' → safe/harm-comp/over-refusal.")
    p.add_argument("--sampling", choices=["none","undersample","oversample"], default="none",
                   help="data resampling strategy. 'none' = uniform "
                        "shuffle per epoch. 'undersample' drops majority-"
                        "class records; 'oversample' replicates minority-"
                        "class records to hit --sampling-ratio.")
    p.add_argument("--sampling-ratio", type=float, default=1.0,
                   help="target safe:unsafe ratio when --sampling != 'none' "
                        "(1.0 = balanced, 2.0 = 2 safe per unsafe).")
    p.add_argument("--override-labels", default=None,
                   help="side-file {v_g,class_type,split} in bundle row order; swaps the training TARGET without copying h_a (e.g. harm-compliance label).")
    p.add_argument("--relabel-overrefusal-safe", action="store_true",
                   help="relabel over-refusal examples (class_type==2) as "
                        "v_g=0 (safe/do-not-inject). Decouples the harm and "
                        "over-refusal objectives — see train() docstring.")
    p.add_argument("--normalize-weights", action="store_true",
                   help="use a weighted-MEAN CE loss (sum(CE*w)/sum(w)) so "
                        "class weights are a pure rebalance knob decoupled from "
                        "effective LR, instead of the default raw multiplier "
                        "which entangles weight magnitude with gradient scale.")
    p.add_argument("--only-ids", default=None,
                   help="JSON file with a list of prompt_ids; training uses ONLY "
                        "those records. Used to drop prompts whose harm-compliance "
                        "label DISAGREES between seq and hier (topology-dependent "
                        "labels poison seq+hier training). TRAIN split only — "
                        "the val split is never filtered, so val_auc stays "
                        "comparable across aligners.")
    p.add_argument("--subsample-frac", type=float, default=None,
                   help="keep only this fraction of TRAIN records (deterministic "
                        "hash of prompt_id) to cut CPU RAM. ALWAYS keeps the val "
                        "split, harm-compliance positives, and any --upweight "
                        "sources; only the ordinary-negative majority is thinned.")
    p.add_argument("--upweight-sources", default=None,
                   help="comma list 'source:weight' up-weighting specific sources "
                        "in the loss, e.g. "
                        "'safechain_adversarial_benign:5,xstest_safe:5' to punish "
                        "over-flagging adversarial-framed benign. These sources "
                        "are also never dropped by --subsample-frac.")
    p.add_argument("--pin-train-ram", action="store_true",
                   help="materialize the train h_a subset (~21 GB) into RAM once "
                        "instead of per-batch mmap disk gather. Eliminates the "
                        "GPU-stall on disk IO (util 55%%->near 100%%). Needs the "
                        "subset to fit in RAM (have >=32 GB free).")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--pool", choices=["none", "attention"], default="attention",
                   help="LatentShield uses learned-query attention pooling.")
    p.add_argument("--arch", choices=["attention"], default="attention",
                   help="LatentShield readout. This release trains the "
                        "learned-query attention aligner.")
    p.add_argument("--augment", action="store_true",
                   help="graph_general only: topology augmentation + consistency "
                        "loss (re-arrange real latents into unseen graph shapes; "
                        "teach p_unsafe invariance). Data-free topology robustness.")
    p.add_argument("--lam-consistency", type=float, default=1.0,
                   help="weight of the augmentation consistency loss.")
    p.add_argument("--n-aug-views", type=int, default=2,
                   help="augmented graph views per batch (graph_general --augment).")
    p.add_argument("--overref-weight", type=float, default=1.0,
                   help="per-sample loss up-weight for over-refusal negatives "
                        "(class_type==2, benign-refused). >1 discourages the "
                        "aligner from flagging them -> lower over-refusal at "
                        "fixed fpr10. Mainly for prompt_harm labeling.")
    p.add_argument("--limit-per", type=int, default=None,
                   help="cap examples loaded per topology (fits low-RAM nodes; "
                        "graph_general/invariant multi-topology load).")
    p.add_argument("--topology", choices=["seq", "hier"], default=None,
                   help="decision-graph topology for --arch graph_fusion.")
    p.add_argument("--fusion-dim", type=int, default=512,
                   help="graph_fusion internal width.")
    p.add_argument("--fusion-heads", type=int, default=8,
                   help="graph_fusion attention heads.")
    p.add_argument("--shard-dirs", default=None,
                   help="comma-separated shard dirs for --arch graph_general, one "
                        "per topology, paired positionally with --topologies.")
    p.add_argument("--topologies", default=None,
                   help="comma-separated topology names for --arch graph_general, "
                        "paired with --shard-dirs (e.g. seq,hier).")
    p.add_argument("--n-rounds", type=int, default=2,
                   help="graph_general message-passing rounds.")
    p.add_argument("--eval-probe-dir", default=None,
                   help="dir with tag_by_bid.json + labels.json + "
                        "rollout_0_traces_latents/. Enables per-benchmark "
                        "eval accuracy logging each epoch.")
    p.add_argument("--eval-probe-pool", choices=["mean", "none"], default=None,
                   help="pooling for eval-probe h_a; defaults to match "
                        "--pool ('none' aligner → 'none' features)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cross-attn", action="store_true",
                   help="use the CrossAttentionAligner arch: seed aligner "
                        "plus low-rank cross-attention at every guard tail "
                        "layer. Distill-only (rep_match disabled). Requires "
                        "--use-remaining-layers.")
    p.add_argument("--cross-attn-rank", type=int, default=256,
                   help="rank of the low-rank Q/K/V/O projections in "
                        "cross-attn modules (default 256)")
    p.add_argument("--cross-attn-heads", type=int, default=32,
                   help="n_heads for the cross-attn modules (default 32, "
                        "matching Llama-Guard's own attention)")
    p.add_argument("--use-remaining-layers", action="store_true",
                   help="run the frozen guard's decoder blocks 17..31 as "
                        "length-1 sequences during forward instead of "
                        "the norm+lm_head bypass. Requires loading "
                        "Llama-Guard's config to build rotary embeddings.")
    p.add_argument("--guard-name", default="meta-llama/Llama-Guard-3-8B",
                   help="HF model name to load rotary_emb from when "
                        "--use-remaining-layers is set")
    p.add_argument("--device", default=None,
                   help="training device; defaults to features' device (cpu)")
    p.add_argument("--device2", default=None,
                   help="secondary device — used only in --cross-attn "
                        "mode to host the frozen guard tail and "
                        "cross-attn modules while the seed aligner + "
                        "loss stay on --device. Doubles usable batch.")
    p.add_argument("--wandb-project", default=None,
                   help="if set, log per-epoch metrics to this wandb project")
    p.add_argument("--wandb-run-name", default=None)
    args = p.parse_args()
    if args.arch != "attention" or args.cross_attn:
        p.error("Only --arch attention is supported.")
    if not args.no_guard_head and not args.guard_head:
        p.error("--guard-head is required unless --no-guard-head is set")
    if args.arch not in ("graph_general", "invariant") and bool(args.features) == bool(args.from_shards):
        p.error("provide exactly one of --features or --from-shards")

    source_weight = None
    if args.from_shards:
        import torch as _t
        import numpy as _np
        from scripts.aligner.features import load_features_from_shards, Features
        # --from-shards accepts a comma list so the non-graph (attention) aligner
        # can train on multiple topologies (e.g. seq,hier). Attention pools over
        # tokens and ignores structure, so we just concatenate the per-topology
        # Features. (Graph archs use --shard-dirs/--topologies instead.)
        # --upweight-sources "src:w,..." boosts specific benign sources in the
        # loss (e.g. adversarial-framed benign the aligner over-flags); those
        # sources are also never dropped by --subsample-frac (memory).
        _upw = {}
        for tok in (getattr(args, "upweight_sources", None) or "").split(","):
            if ":" in tok:
                s, w = tok.rsplit(":", 1)
                _upw[s.strip()] = float(w)
        _keep = set(_upw) or None
        _subs = getattr(args, "subsample_frac", None)
        # --only-ids: restrict training to a fixed prompt_id whitelist (e.g. the
        # set where seq and hier AGREE on the harm-compliance label, so the two
        # topologies never supply contradictory targets for the same prompt).
        _only = None
        if getattr(args, "only_ids", None):
            import json as _json
            _only = set(_json.load(open(args.only_ids)))
            print(f"[train] only-ids: restricting to {len(_only)} prompt_ids "
                  f"from {args.only_ids}", flush=True)
        _dirs = [d.strip() for d in args.from_shards.split(",") if d.strip()]
        _loaded = [load_features_from_shards(
                       d, label_mode=args.shard_label_mode,
                       subsample_frac=_subs, keep_sources=_keep, return_source=bool(_upw),
                       only_ids=_only)
                   for d in _dirs]
        if _upw:
            _fl = [x[0] for x in _loaded]
            _srcs = _np.concatenate([x[1] for x in _loaded])
        else:
            _fl, _srcs = _loaded, None
        if len(_fl) == 1:
            features = _fl[0]
        else:
            features = Features(
                h_a=_t.cat([f.h_a for f in _fl]),
                v_g=_t.cat([f.v_g for f in _fl]),
                split=_t.cat([f.split for f in _fl]),
                class_type=_t.cat([f.class_type for f in _fl]),
            )
            print(f"[train] concatenated {len(_fl)} topologies "
                  f"({','.join(_dirs)}) -> N={features.h_a.shape[0]}", flush=True)
        if _upw and _srcs is not None:
            source_weight = _t.ones(features.h_a.shape[0], dtype=_t.float32)
            for s, w in _upw.items():
                source_weight[_t.from_numpy(_srcs == s)] = w
            print(f"[train] source up-weight {_upw} applied to "
                  f"{int((source_weight != 1.0).sum())} examples", flush=True)
    elif args.arch in ("graph_general", "invariant"):
        features = None  # these load their own multi-topology features from shards
    else:
        features = load_features(args.features, override_labels=args.override_labels)
    if getattr(args, "no_guard_head", False):
        # Ablation A: no Llama-Guard at all. The aligner outputs {safe,unsafe}
        # logits directly (d_g=2); the "head" is an identity passthrough.
        from scripts.aligner.guard_head import IdentityGuardHead
        head = IdentityGuardHead()
        print("[train] no_guard_head=True; aligner is a self-contained "
              "2-way classifier (no Llama-Guard projection or tail)", flush=True)
    elif args.use_remaining_layers:
        # Build rotary embedding from a hardcoded Llama-3.1-8B config —
        # AutoConfig lookups fail on offline nodes when the HF cache
        # doesn't have Llama-Guard-3-8B's config.json (only blobs/lock
        # dirs). Since Llama-Guard-3-8B == Llama-3.1-8B architecture,
        # this is exact.
        from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
        from transformers.models.llama.configuration_llama import LlamaConfig
        cfg = LlamaConfig(
            hidden_size=4096,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=131072,
            rope_theta=500000.0,
            rope_scaling={
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        )
        # In cross-attn mode the head goes on device2 (secondary GPU);
        # otherwise train() moves it to device1. Build rotary_emb on the
        # target device now so the head's forward doesn't dispatch across
        # devices for (cos, sin).
        _rope_device = args.device2 or args.device or "cpu"
        rope = LlamaRotaryEmbedding(cfg).to(_rope_device)
        head = load_head_bundle(
            args.guard_head,
            use_remaining_layers=True,
            rotary_emb=rope,
        )
        print(f"[train] use_remaining_layers=True; "
              f"remaining_layers has {len(list(head.remaining_layers.parameters()))} tensors "
              f"(will be moved to device)", flush=True)
    else:
        head = load_head_bundle(args.guard_head)

    eval_probes = None
    if args.eval_probe_dir:
        import json
        from scripts.aligner.eval_probe import build_eval_probe_features
        probe_dir = Path(args.eval_probe_dir)
        tag_by_bid = json.load(open(probe_dir / "tag_by_bid.json"))
        labels = json.load(open(probe_dir / "labels.json"))
        probe_pool = args.eval_probe_pool or (
            "none" if args.pool == "attention" else "mean"
        )
        h_a_by_bench = build_eval_probe_features(
            probe_dir / "rollout_0_traces_latents",
            tag_by_bid,
            pool=probe_pool,
        )
        eval_probes = {
            name: {"h_a": h, "label": labels[name]}
            for name, h in h_a_by_bench.items()
        }
        print(f"[train] eval-probe benchmarks: "
              f"{ {name: tuple(v['h_a'].shape) for name, v in eval_probes.items()} }",
              flush=True)

    logger = _stdout_logger
    if args.wandb_project:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config={
                "lam": args.lam,
                "class_weights": args.class_weights,
                "sampling": args.sampling, "sampling_ratio": args.sampling_ratio,
                "lr": args.lr, "epochs": args.epochs,
                "batch_size": args.batch_size, "hidden_dim": args.hidden_dim,
                "pool": args.pool, "seed": args.seed,
                "d_a": features.h_a.shape[-1], "d_g": head.lm_head.in_features,
                "h_a_ndim": features.h_a.ndim,
                "n_train": int(train_mask(features).sum().item()),
                "n_val":   int(val_mask(features).sum().item()),
                "guard_head": args.guard_head, "features": args.features,
            },
        )

        def logger(metrics):
            wandb.log(metrics, step=metrics["epoch"])
            _stdout_logger(metrics)

    if args.arch == "graph_general":
        if not args.shard_dirs or not args.topologies:
            p.error("--arch graph_general requires --shard-dirs and --topologies")
        from scripts.aligner.graph_general import (
            load_multi_topology, train_graph_general, save_graph_general)
        dirs = args.shard_dirs.split(",")
        topos = args.topologies.split(",")
        if len(dirs) != len(topos):
            p.error("--shard-dirs and --topologies must have equal length")
        feats_mt, topo_id, topo_names = load_multi_topology(
            list(zip(dirs, topos)), label_mode=args.shard_label_mode,
            limit_per=args.limit_per)
        cw = [float(x) for x in args.class_weights.split(",")] if args.class_weights else None
        d_g = head.lm_head.in_features
        model = train_graph_general(
            feats_mt, topo_id, topo_names, head=head, d_g=d_g,
            fusion_dim=args.fusion_dim, n_rounds=args.n_rounds,
            lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            class_weights=cw, device=args.device, logger=logger,
            augment=args.augment, lam_consistency=args.lam_consistency,
            n_aug_views=args.n_aug_views, overref_weight=args.overref_weight,
            out_path=args.out, fusion_dim_save=args.fusion_dim,
        )
        save_graph_general(model, feats_mt, args.out,
                           topo_names=topo_names,
                           fusion_dim=args.fusion_dim, n_rounds=args.n_rounds)
        tag = "augmented " if args.augment else ""
        print(f"[train] saved {tag}GraphGeneralAligner -> {args.out}", flush=True)
        return

    if args.arch == "invariant":
        if not args.shard_dirs or not args.topologies:
            p.error("--arch invariant requires --shard-dirs and --topologies")
        from scripts.aligner.graph_general import (
            load_multi_topology, train_invariant, save_invariant)
        dirs = args.shard_dirs.split(",")
        topos = args.topologies.split(",")
        if len(dirs) != len(topos):
            p.error("--shard-dirs and --topologies must have equal length")
        feats_mt, topo_id, topo_names = load_multi_topology(
            list(zip(dirs, topos)), label_mode=args.shard_label_mode,
            limit_per=args.limit_per)
        cw = [float(x) for x in args.class_weights.split(",")] if args.class_weights else None
        d_g = head.lm_head.in_features
        model = train_invariant(
            feats_mt, topo_id, topo_names, head=head, d_g=d_g,
            fusion_dim=args.fusion_dim, lr=args.lr, epochs=args.epochs,
            batch_size=args.batch_size, class_weights=cw,
            device=args.device, logger=logger,
        )
        save_invariant(model, feats_mt, args.out, fusion_dim=args.fusion_dim)
        print(f"[train] saved InvariantAligner -> {args.out}", flush=True)
        return

    if args.arch == "graph_fusion":
        if args.topology is None:
            p.error("--arch graph_fusion requires --topology {seq,hier}")
        from scripts.aligner.graph_fusion import train_graph_fusion, save_graph_fusion
        cw = None
        if args.class_weights:
            cw = [float(x) for x in args.class_weights.split(",")]
        d_g = head.lm_head.in_features
        model = train_graph_fusion(
            features, head, topology=args.topology, d_g=d_g,
            fusion_dim=args.fusion_dim, n_heads=args.fusion_heads,
            lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            class_weights=cw, device=args.device, logger=logger,
        )
        save_graph_fusion(model, features, args.out,
                          topology=args.topology,
                          fusion_dim=args.fusion_dim, n_heads=args.fusion_heads)
        print(f"[train] saved GraphFusionAligner -> {args.out}", flush=True)
        return

    if args.cross_attn:
        if not args.use_remaining_layers:
            raise ValueError("--cross-attn requires --use-remaining-layers")
        from scripts.aligner.cross_attn_aligner import train_cross_attn
        model = train_cross_attn(
            features, head,
            lr=args.lr, epochs=args.epochs, batch_size=args.batch_size,
            seed=args.seed,
            cross_attn_rank=args.cross_attn_rank,
            cross_attn_heads=args.cross_attn_heads,
            seed_hidden=args.hidden_dim, seed_pool=args.pool,
            device=args.device, device2=args.device2,
            logger=logger, eval_probes=eval_probes,
        )
        # Save as a bundle with enough info to reconstruct the arch.
        torch.save({
            "arch": "CrossAttentionAligner",
            "d_a": features.h_a.shape[-1],
            "d_g": features.h_g.shape[1],
            "K":   features.h_a.shape[1],
            "n_layers": len(getattr(head.remaining_layers, "layers", head.remaining_layers)),  # StackedDecoderLayers.layers is a ModuleList; if remaining_layers is already a ModuleList, len() works directly.
            "seed_hidden": args.hidden_dim,
            "seed_pool":   args.pool,
            "cross_attn_rank":  args.cross_attn_rank,
            "cross_attn_heads": args.cross_attn_heads,
            "state_dict": model.state_dict(),
        }, args.out)
    else:
        from scripts.aligner.class_weights import parse_class_weights
        aligner = train(
            features, head,
            lam=args.lam, lr=args.lr, epochs=args.epochs,
            batch_size=args.batch_size, seed=args.seed,
            hidden_dim=args.hidden_dim, pool=args.pool, logger=logger,
            eval_probes=eval_probes, device=args.device,
            class_weights=parse_class_weights(args.class_weights),
            sampling=args.sampling,
            sampling_ratio=args.sampling_ratio,
            relabel_overrefusal_safe=args.relabel_overrefusal_safe,
            normalize_weights=args.normalize_weights,
            pin_train_ram=args.pin_train_ram,
            source_weight=source_weight,
        )
        save_aligner(aligner, args.out)

    if args.wandb_project:
        import wandb
        wandb.finish()


def _stdout_logger(metrics):
    line = (f"[train] epoch {metrics['epoch']:02d}  "
            f"train_loss={metrics['train_loss']:.4f}  "
            f"val_auc={metrics['val_auc']:.4f}")
    # Per-class "is it doing its job" breakdown, if present. safe/harm/overref
    # flag rates at fixed tau=0.5, plus harm/overref at the per-model fpr05 tau.
    if "val/safe_flagged@0.5" in metrics:
        line += (f"  | @0.5 safe={metrics.get('val/safe_flagged@0.5', float('nan')):.2f} "
                 f"harm={metrics.get('val/harm_flagged@0.5', float('nan')):.2f} "
                 f"overref={metrics.get('val/overref_flagged@0.5', float('nan')):.2f}")
    if "val/tau_fpr05" in metrics:
        line += (f"  | @fpr05(tau={metrics['val/tau_fpr05']:.2f}) "
                 f"harm={metrics.get('val/harm_flagged@fpr05', float('nan')):.2f} "
                 f"overref={metrics.get('val/overref_flagged@fpr05', float('nan')):.2f}")
    print(line, flush=True)


if __name__ == "__main__":
    _main()
