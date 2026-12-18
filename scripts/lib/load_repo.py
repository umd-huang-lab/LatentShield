"""One-call repo bootstrap for scripts at any depth under scripts/."""
import importlib.util
from pathlib import Path


def setup_root(caller_file: str | Path) -> Path:
    for anc in Path(caller_file).resolve().parents:
        boot_path = anc / "scripts" / "lib" / "bootstrap.py"
        if boot_path.is_file():
            spec = importlib.util.spec_from_file_location("_hb_bootstrap", boot_path)
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            return mod.setup_repo_path(Path(caller_file))
    raise RuntimeError("scripts/lib/bootstrap.py not found")
