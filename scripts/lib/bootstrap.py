"""Bootstrap repo root on sys.path for scripts under scripts/."""
import sys
from pathlib import Path


def setup_repo_path(start: Path | None = None) -> Path:
    d = (start or Path(__file__)).resolve()
    if d.is_file():
        d = d.parent
    while d != d.parent:
        if (d / "generate_completions.py").is_file() and (d / "scripts").is_dir():
            s = str(d)
            if s not in sys.path:
                sys.path.insert(0, s)
            return d
        d = d.parent
    raise RuntimeError("HarmBench repo root not found (expected generate_completions.py)")


def chdir_repo(start: Path | None = None) -> Path:
    import os

    root = setup_repo_path(start)
    os.chdir(root)
    return root
