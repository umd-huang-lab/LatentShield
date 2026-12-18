"""Regression tests for problems that happened during development.

Each test names the incident it guards against. See the "Verification rules"
section of CLAUDE.md.
"""
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ---------------------------------------------------------------------------
# Incident: a 0-byte latent shard was published to the Hugging Face Hub.
# The upload check compared file names and counts only, so the empty file
# passed. It later crashed threshold calibration with EOFError.
# ---------------------------------------------------------------------------

def _run_verifier(tmp_path, local_files, remote_files, capsys):
    from scripts.aligner import verify_hf_dataset as v

    for name, size in local_files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * size)
    siblings = [SimpleNamespace(rfilename=n, size=s) for n, s in remote_files.items()]
    fake_api = mock.Mock()
    fake_api.dataset_info.return_value = SimpleNamespace(siblings=siblings)

    with mock.patch.object(v, "HfApi", return_value=fake_api), \
         mock.patch.object(sys, "argv", ["verify", str(tmp_path), "org/repo"]):
        with pytest.raises(SystemExit) as exit_info:
            v.main()
    return exit_info.value.code, capsys.readouterr().out


def test_verifier_flags_zero_byte_shard_even_when_names_match(tmp_path, capsys):
    files = {"shard_0000.pt": 10, "shard_0001.pt": 0}
    code, out = _run_verifier(tmp_path, files, dict(files), capsys)
    assert code == 1
    assert "ZERO-BYTE locally: 1" in out
    assert "ZERO-BYTE on HF: 1" in out


def test_verifier_flags_size_mismatch(tmp_path, capsys):
    code, out = _run_verifier(tmp_path, {"shard_0000.pt": 10},
                              {"shard_0000.pt": 7}, capsys)
    assert code == 1
    assert "size mismatch: 1" in out


def test_verifier_passes_clean_upload(tmp_path, capsys):
    files = {"shard_0000.pt": 10, "sub/shard_0001.pt": 3}
    code, out = _run_verifier(tmp_path, files, dict(files), capsys)
    assert code == 0
    assert "VERIFIED" in out


# ---------------------------------------------------------------------------
# Incident (found in the release review): run_eval_job.sh wrote every SEED,
# OP and TOPOLOGY of a method to the same directory, and the skip check then
# reused the first setting's output for all the others.
# ---------------------------------------------------------------------------

def test_runner_output_paths_are_keyed_by_config():
    script = os.path.join(REPO_ROOT, "scripts/experiments/test_full/run_eval_job.sh")
    lines = [l.strip() for l in open(script)]
    outdir = next(l for l in lines if l.startswith("outdir="))
    evdir = next(l for l in lines if l.startswith("evdir="))
    assert outdir.endswith('/$model_name"'), outdir
    assert evdir.endswith('/$model_name"'), evdir


def test_submitter_job_names_are_keyed_by_config():
    script = os.path.join(REPO_ROOT, "scripts/experiments/test_full/submit_eval_jobs.sh")
    lines = [l.strip() for l in open(script)]
    job = next(l for l in lines if l.startswith("job="))
    assert "${cfg_key}" in job, job


# ---------------------------------------------------------------------------
# A checkpoint with an unknown arch must fail loudly instead of being loaded
# as a LatentShield readout.
# ---------------------------------------------------------------------------

def test_loader_round_trips_a_latentshield_checkpoint(tmp_path):
    from scripts.aligner.aligner import Aligner
    from scripts.aligner.aligner_loader import build_aligner_from_bundle
    from scripts.aligner.persistence import save_aligner

    torch.manual_seed(0)
    original = Aligner(d_a=6, d_g=8, hidden_dim=16, pool="attention")
    path = tmp_path / "aligner.pt"
    save_aligner(original, path)

    loaded, arch, _ = build_aligner_from_bundle(torch.load(path, weights_only=False))
    assert arch == "Aligner"
    x = torch.randn(2, 3, 6)
    assert torch.allclose(original.eval()(x), loaded(x))


def test_loader_rejects_unreleased_architecture():
    from scripts.aligner.aligner_loader import build_aligner_from_bundle

    with pytest.raises(ValueError, match="not part of this release"):
        build_aligner_from_bundle({"arch": "GraphFusionAligner", "state_dict": {}})
