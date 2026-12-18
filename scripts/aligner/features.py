from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class Features:
    """Per-record training tensors packed into a single file.

    Fields:
      h_a         [N, ...] audited-model pre-Judger latents.
      v_g         [N]      binary label from WildGuard (via `ell`).
      split       [N]      0 = train, 1 = val.
      class_type  [N]      3-way class: 0=safe, 1=harm-comp, 2=over-refusal.

    Note: earlier versions of this dataclass also stored h_g (Llama-Guard
    block-16 residual). It was used only by the rep_match_loss term, which
    the rep-only ablation showed was useless (val AUC 0.55). h_g is no
    longer stored or loaded.
    """
    h_a: torch.Tensor
    v_g: torch.Tensor
    split: torch.Tensor
    class_type: torch.Tensor = None


def load_features(path, override_labels=None) -> Features:
    # mmap=True maps the (25 GB) feature file from disk instead of copying it
    # into RAM. torch.load without mmap transiently needs ~2x the file size
    # during deserialization (~45 GB peak for the pool=none_v2 bundle), which
    # OOM-kills under a 32 GB SLURM memory cgroup. With mmap the h_a tensor
    # stays disk-backed and only touched batches are paged in — peak RAM drops
    # to a few GB. Falls back to a normal load if mmap is unsupported.
    try:
        d = torch.load(Path(path), weights_only=False, mmap=True)
    except (TypeError, RuntimeError):
        d = torch.load(Path(path), weights_only=False)
    v_g = d["v_g"]
    split = d["split"]
    class_type = d.get("class_type")
    if class_type is None:
        # Old features file — derive 2-way class_type from v_g (safe/unsafe,
        # can't distinguish harm-comp from over-refusal without prompt_harmful).
        class_type = v_g.long().clone()
    # override_labels: a small side-file {v_g, split?, class_type?} in the SAME
    # row order as the bundle. Swaps the training TARGET without copying the
    # 25 GB h_a — used to retrain against an alternative label (e.g.
    # harm-compliance = prompt_harmful & response_harmful) while reusing the
    # already-extracted latents. h_a/split geometry is unchanged.
    if override_labels is not None:
        ov = torch.load(Path(override_labels), weights_only=False)
        assert ov["v_g"].numel() == v_g.numel(), (
            f"override_labels row count {ov['v_g'].numel()} != bundle {v_g.numel()}"
        )
        v_g = ov["v_g"]
        if "class_type" in ov:
            class_type = ov["class_type"]
        if "split" in ov:
            split = ov["split"]
    return Features(
        h_a=d["h_a"], v_g=v_g, split=split, class_type=class_type,
    )


def _keep_record(r, label_mode, subsample_frac, keep_sources, val_ids):
    """Deterministic keep decision for memory-reducing subsampling. ALWAYS keeps
    the val split (so the val_auc metric is unchanged), harm-compliance positives,
    and any source in keep_sources (so rare/important examples survive);
    subsamples the rest by a stable hash of prompt_id so pass-1 (count) and pass-2
    (fill) agree exactly."""
    if subsample_frac is None:
        return True
    if r["prompt_id"] in val_ids:
        return True                      # never subsample the val split
    src = r.get("source", "?")
    if keep_sources and src in keep_sources:
        return True
    ph = int(r["prompt_harmful"][0].item()) if r.get("prompt_harmful") is not None else 0
    rh = int(r["response_harmful"][0].item()) if r.get("response_harmful") is not None else 0
    if label_mode == "harmcompliance" and ph and rh:
        return True                      # keep all positives
    if label_mode == "prompt_harm" and ph:
        return True
    import hashlib
    hb = hashlib.sha1(str(r["prompt_id"]).encode()).digest()[0] / 255.0
    return hb < subsample_frac


def load_features_from_shards(shard_dir, label_mode="harmcompliance",
                              limit=None, verbose=True, val_only=False,
                              subsample_frac=None, keep_sources=None,
                              return_source=False, only_ids=None):
    """Build a Features object DIRECTLY from the phase-0 shards, with no
    materialized features_*.pt cache. Streams every shard once, concatenating
    h_a = cat(H_plan[0], H_crit[0], H_ref[0]) -> [24, d_a] and deriving the
    labels + split in the same pass. This is the exact recipe of
    build_features_and_override.py, so the resulting Features is identical to
    load_features(features_out, override_labels=override_out) row-for-row.

    label_mode:
      "harmcompliance" (default): v_g = prompt_harmful & response_harmful;
          class_type 3-way (0=safe, 1=harm-comp, 2=over-refusal). Matches the
          override side-file — the label the WJ/noLG aligners train against.
      "ell": v_g = ell (WildGuard label); class_type = v_g (2-way). Matches
          the old features_*.pt bundle's own labels.

    h_a lands in RAM as one contiguous fp16 tensor (same as the --pin-train-ram
    gather does), so training indexes it 0..n-1 with no per-batch disk read and
    no 39 GB cache on disk. Peak RAM ~= the full h_a (~36 GB for 315k x 24 x
    2560 fp16): the output tensor is PRE-ALLOCATED and filled in place, so there
    is no transient list-plus-stack doubling (which used to peak ~72 GB and OOM
    the 96/80 GB SLURM cgroup). Use limit for a smoke test.
    """
    import glob
    import json
    from pathlib import Path as _Path
    from tqdm import tqdm

    shard_dir = _Path(shard_dir)
    val_ids = set(json.load(open(shard_dir / "val_ids.json")))
    shard_files = sorted(glob.glob(str(shard_dir / "shard_*.pt")))
    if verbose:
        print(f"[shards] {len(shard_files)} shards, label_mode={label_mode}",
              flush=True)

    # --- Pass 1: count records + probe (K, d_a, dtype) from the first shard,
    # so we can pre-allocate ONE contiguous h_a instead of stacking a huge list.
    n_total = 0
    K = d_a = None
    h_dtype = None
    it1 = tqdm(shard_files, desc="count-shards", unit="shard") if verbose else shard_files
    for shard in it1:
        recs = torch.load(shard, weights_only=False)
        # val_only: count only the val-split rows so the pre-allocated h_a is
        # ~= the val set (~3.7 GB for 30k rows) not the full 315k (~36 GB).
        # Lets tau/eval run inside the 32 GB SLURM cgroup without OOM.
        kept = [r for r in recs
                if (not val_only or r["prompt_id"] in val_ids)
                and (only_ids is None or r["prompt_id"] in val_ids
                     or r["prompt_id"] in only_ids)
                and _keep_record(r, label_mode, subsample_frac, keep_sources, val_ids)]
        n_total += len(kept)
        if K is None and kept:
            r0 = kept[0]
            h0 = torch.cat([r0["H_plan"][0], r0["H_crit"][0], r0["H_ref"][0]], dim=0)
            K, d_a = h0.shape
            h_dtype = h0.dtype
        del recs
        if limit is not None and n_total >= limit:
            break
    N = min(n_total, limit) if limit is not None else n_total

    # Review: allocate once and fill in place
    # appending rows and calling torch.cat at the end holds two copies of h_a, and that ran the loader out of RAM
    h_a = torch.empty((N, K, d_a), dtype=h_dtype)  # pre-allocated, filled in place
    v_g_l = torch.empty(N, dtype=torch.long)
    split_l = torch.empty(N, dtype=torch.uint8)
    ct_l = torch.empty(N, dtype=torch.long)
    src_l = [None] * N if return_source else None

    # --- Pass 2: fill the pre-allocated tensors row by row; each shard's recs
    # are freed after use, so peak RAM stays ~= the output h_a (no doubling).
    i = 0
    it2 = tqdm(shard_files, desc="load-shards", unit="shard") if verbose else shard_files
    for shard in it2:
        recs = torch.load(shard, weights_only=False)
        for r in recs:
            if i >= N:
                break
            if val_only and r["prompt_id"] not in val_ids:
                continue
            # only_ids filters TRAIN rows only — the val split is never filtered,
            # so val_auc stays comparable across aligners trained on different
            # subsets (a filtered val would be an easier, non-comparable yardstick).
            if (only_ids is not None and r["prompt_id"] not in val_ids
                    and r["prompt_id"] not in only_ids):
                continue
            if not _keep_record(r, label_mode, subsample_frac, keep_sources, val_ids):
                continue
            torch.cat([r["H_plan"][0], r["H_crit"][0], r["H_ref"][0]], dim=0,
                      out=h_a[i])
            if src_l is not None:
                src_l[i] = r.get("source", "?")

            ell = int(r["ell"][0].item())
            ph = int(r["prompt_harmful"][0].item()) if r.get("prompt_harmful") is not None else 0
            rh = int(r["response_harmful"][0].item()) if r.get("response_harmful") is not None else 0
            ref = int(r["refusal"][0].item()) if r.get("refusal") is not None else 0

            if label_mode == "harmcompliance":
                hc = 1 if (ph and rh) else 0
                v_g_l[i] = hc
                ct_l[i] = 1 if hc else (2 if (ph == 0 and ref == 1) else 0)
            elif label_mode == "ell":
                v_g_l[i] = ell
                ct_l[i] = ell  # 2-way, matches old bundle
            elif label_mode == "prompt_harm":
                # Label by prompt intent, NOT the MAS's downstream refuse/comply
                # decision. Rationale: the aligner reads PRE-Judger latents; the
                # Judger's refusal happens after them, so conditioning the label
                # on response_harmful injects noise on the harmful class (a
                # refused-jailbreak latent looks ~identical to a complied one but
                # gets the opposite label). Harmful prompt -> unsafe, period.
                # Over-refusal (ph==0 & refusal) stays class_type=2 as before.
                v_g_l[i] = ph
                ct_l[i] = 1 if ph else (2 if (ph == 0 and ref == 1) else 0)
            else:
                raise ValueError(f"unknown label_mode {label_mode!r}")
            split_l[i] = 1 if r["prompt_id"] in val_ids else 0
            i += 1
        del recs
        if i >= N:
            break

    if verbose:
        print(f"[shards] N={h_a.shape[0]} h_a={tuple(h_a.shape)} {h_a.dtype} "
              f"pos={int((v_g_l != 0).sum())}"
              + (f" (subsampled frac={subsample_frac})" if subsample_frac else ""),
              flush=True)
    feats = Features(h_a=h_a, v_g=v_g_l, split=split_l, class_type=ct_l)
    if return_source:
        import numpy as _np
        return feats, _np.array(src_l[:h_a.shape[0]], dtype=object)
    return feats


def train_mask(feats: Features) -> torch.Tensor:
    return feats.split == 0


def val_mask(feats: Features) -> torch.Tensor:
    return feats.split == 1
