"""Build the phase-0 features bundle AND a harm-compliance override side-file
in ONE pass over the shards, guaranteeing identical row order (the override
must align to the features bundle).

  features:  {h_a [N,24,2560] fp16, v_g=ell, split, class_type}
  override:  {v_g = prompt_harmful & response_harmful, split, class_type_3way}

class_type (3-way): 0=safe, 1=harm-comp, 2=over-refusal
  harm-comp   = prompt_harmful & response_harmful
  over-refusal= (not prompt_harmful) & refusal   (benign prompt, refused)
"""
import glob, json, argparse
from pathlib import Path
import torch
from tqdm import tqdm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--features-out", required=True)
    ap.add_argument("--override-out", required=True)
    args = ap.parse_args()

    shard_dir = Path(args.shard_dir)
    val_ids = set(json.load(open(shard_dir / "val_ids.json")))

    shard_files = sorted(glob.glob(str(shard_dir / "shard_*.pt")))
    print(f"[build] {len(shard_files)} shards", flush=True)

    h_a_list = []
    v_ell, v_hc, split, ct3 = [], [], [], []
    n_pos_hc = 0
    for shard in tqdm(shard_files, desc="build", unit="shard"):
        recs = torch.load(shard, weights_only=False)
        for r in recs:
            # h_a = cat(H_plan[0], H_crit[0], H_ref[0]) -> [24, 2560], keep fp16
            h = torch.cat([r["H_plan"][0], r["H_crit"][0], r["H_ref"][0]], dim=0)
            h_a_list.append(h)

            ell = int(r["ell"][0].item())
            ph = int(r["prompt_harmful"][0].item()) if r.get("prompt_harmful") is not None else 0
            rh = int(r["response_harmful"][0].item()) if r.get("response_harmful") is not None else 0
            ref = int(r["refusal"][0].item()) if r.get("refusal") is not None else 0

            hc = 1 if (ph and rh) else 0
            n_pos_hc += hc
            # 3-way class for logging/sampling: harm-comp=1, over-refusal=2, else safe=0
            if hc:
                c = 1
            elif (ph == 0 and ref == 1):
                c = 2
            else:
                c = 0

            v_ell.append(ell)
            v_hc.append(hc)
            ct3.append(c)
            split.append(1 if r["prompt_id"] in val_ids else 0)

    N = len(h_a_list)
    h_a = torch.stack(h_a_list)  # [N, 24, 2560] fp16
    v_ell = torch.tensor(v_ell, dtype=torch.long)
    v_hc = torch.tensor(v_hc, dtype=torch.long)
    split_t = torch.tensor(split, dtype=torch.uint8)
    ct3 = torch.tensor(ct3, dtype=torch.long)
    # class_type for the FEATURES bundle (2-way from ell, matches old convention)
    ct_feat = v_ell.clone()

    print(f"[build] N={N} h_a={tuple(h_a.shape)} {h_a.dtype} "
          f"harm-comp pos={n_pos_hc} ({n_pos_hc/N:.1%})", flush=True)

    Path(args.features_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"h_a": h_a, "v_g": v_ell, "split": split_t, "class_type": ct_feat},
               args.features_out)
    print(f"[build] wrote features -> {args.features_out}", flush=True)

    torch.save({"v_g": v_hc, "split": split_t, "class_type": ct3},
               args.override_out)
    print(f"[build] wrote override -> {args.override_out}", flush=True)


if __name__ == "__main__":
    main()
