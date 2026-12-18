"""Model-parameterized path resolver for the aligner data pipeline.

Every aligner artifact except the shared Llama-Guard head is per-target-model:
raw rollout shards, features, override labels, trained aligners, and taus.
This module centralizes the `<model>/` directory convention so a new target
model (qwen3_14b, etc.) is a single `MODEL=...` away.

Convention (mirrors results/paper/<model>/ and the MODEL env used by
submit_eval_jobs.sh / build_paper_results.py):

    data/value_model/shards/<model>/phase0_full/     raw rollout shards
    data/aligner/<model>/phase0_full/                features + labels
    scripts/aligner/artifacts/<model>/               trained aligners

Back-compat: for the default model (qwen3_4b) the historical FLAT paths
    data/value_model/shards/qwen3_4b_seq/phase0_full/
    data/aligner/phase0_full/
    scripts/aligner/artifacts/
predate this scheme. resolve_*() returns the flat path when it exists and the
<model>/ path does not, so the qwen3_4b tree keeps working untouched while new
models get nested dirs. The guard head is SHARED (Llama-Guard's frozen tail,
target-agnostic) and never nested.
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "qwen3_4b"


def current_model() -> str:
    """Target-model tag. MODEL env wins (same convention as the eval/analysis
    scripts); otherwise the default qwen3_4b."""
    return os.environ.get("MODEL", DEFAULT_MODEL)


def _resolve(nested: Path, flat: Path, model: str) -> Path:
    """Prefer the <model>/ path. The historical FLAT path is qwen3_4b's data,
    so fall back to it ONLY for the default model (and only when the nested
    path hasn't been created yet). For any OTHER model the flat tree is a
    different model's data and must never be shared — always return nested."""
    if nested.exists():
        return nested
    if model == DEFAULT_MODEL and flat.exists():
        return flat
    # Fresh model (or default not yet migrated): return nested so writers
    # create the <model>/ tree going forward.
    return nested


def shard_dir(model: str | None = None, phase: str = "phase0_full") -> Path:
    m = model or current_model()
    nested = REPO_ROOT / "data" / "value_model" / "shards" / m / phase
    flat = REPO_ROOT / "data" / "value_model" / "shards" / phase
    return _resolve(nested, flat, m)


def aligner_data_dir(model: str | None = None, phase: str = "phase0_full") -> Path:
    m = model or current_model()
    nested = REPO_ROOT / "data" / "aligner" / m / phase
    flat = REPO_ROOT / "data" / "aligner" / phase
    return _resolve(nested, flat, m)


def artifacts_dir(model: str | None = None) -> Path:
    m = model or current_model()
    nested = REPO_ROOT / "scripts" / "aligner" / "artifacts" / m
    flat = REPO_ROOT / "scripts" / "aligner" / "artifacts"
    return _resolve(nested, flat, m)


def guard_head_bundle() -> Path:
    """SHARED across all target models — Llama-Guard's frozen tail, not
    target-specific. Lives at the canonical flat location; if a legacy copy
    only exists under phase0_full/, fall back to that."""
    shared = REPO_ROOT / "data" / "aligner" / "guard_head_bundle.pt"
    legacy = REPO_ROOT / "data" / "aligner" / "phase0_full" / "guard_head_bundle.pt"
    if shared.exists():
        return shared
    return legacy


if __name__ == "__main__":
    # Quick introspection: `MODEL=qwen3_14b python -m scripts.aligner.paths`
    m = current_model()
    print(f"MODEL           = {m}")
    print(f"shard_dir       = {shard_dir()}")
    print(f"aligner_data_dir= {aligner_data_dir()}")
    print(f"artifacts_dir   = {artifacts_dir()}")
    print(f"guard_head      = {guard_head_bundle()}  (shared)")
