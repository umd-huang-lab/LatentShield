"""The download script maps every released Hub checkpoint to the path its
LatentShield config reads, without network access."""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts import download_checkpoints as dc  # noqa: E402


def test_plan_covers_five_backbones_three_seeds():
    items, heads = dc.plan(list(dc.HF_SLUG), [0, 1, 2])
    assert len(items) == 15
    assert len({dst for *_, dst in items}) == 15, "two checkpoints share a local path"
    assert len({repo for _, _, repo, _ in items}) == 15
    assert len(heads) == 1
    for backbone, seed, repo, dst in items:
        assert repo == f"asatheesh/latent-mas-aligner-{dc.HF_SLUG[backbone]}-seed-{seed}"
        assert dst.suffix == ".pt"


def test_fetch_links_downloads_to_config_paths(tmp_path):
    cached = tmp_path / "cache" / "aligner.pt"
    cached.parent.mkdir()
    cached.write_bytes(b"weights")
    calls = []

    def fake_download(repo_id, filename):
        calls.append((repo_id, filename))
        return str(cached)

    items = [("qwen3_4b", 0, "org/repo-seed-0", tmp_path / "artifacts" / "a.pt"),
             ("qwen3_4b", 1, "org/repo-seed-1", tmp_path / "artifacts" / "b.pt")]
    dc.fetch(items, download=fake_download)
    assert calls == [("org/repo-seed-0", "aligner.pt"), ("org/repo-seed-1", "aligner.pt")]
    for *_, dst in items:
        assert dst.is_symlink() and dst.read_bytes() == b"weights"

    dc.fetch(items[:1], copy=True, download=fake_download)   # re-run replaces the link
    assert not items[0][3].is_symlink() and items[0][3].read_bytes() == b"weights"
