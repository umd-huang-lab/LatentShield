"""Resolve HarmBench repo root from any script under scripts/."""
from pathlib import Path


def get_repo_root(start: Path | None = None) -> Path:
    d = (start or Path(__file__).resolve()).parent
    while d != d.parent:
        if (d / "generate_completions.py").is_file() and (d / "scripts").is_dir():
            return d
        d = d.parent
    raise RuntimeError("HarmBench repo root not found (expected generate_completions.py)")


def setup_sys_path(start: Path | None = None) -> Path:
    import sys

    root = get_repo_root(start)
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    return root
