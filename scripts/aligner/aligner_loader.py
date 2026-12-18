"""One arch-aware constructor for aligner bundles, shared by the eval loaders
(deploy, compute_tau) and the latent_mas runtime. Dispatches on the bundle's
`arch` key. Flat legacy bundles have no `arch` key -> Aligner."""
import torch  # noqa: F401


def build_aligner_from_bundle(d):
    """d: a torch.load'd aligner bundle dict.
    Returns (module[eval()], arch_name, meta) where meta carries topology info
    for graph archs (empty for flat Aligner)."""
    arch = d.get("arch") or "Aligner"
    if arch == "Aligner":
        from scripts.aligner.aligner import Aligner
        m = Aligner(d_a=int(d["d_a"]), d_g=int(d["d_g"]),
                    hidden_dim=d["hidden_dim"], pool=d["pool"])
        meta = {}
    else:
        raise ValueError(
            f"aligner arch {arch!r} is not part of this release. "
            "LatentShield checkpoints use arch='Aligner' "
            "(learned-query attention pooling plus the MLP aligner)."
        )
    m.load_state_dict(d["state_dict"])
    m.eval()
    return m, arch, meta
