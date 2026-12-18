#!/usr/bin/env python3
"""Build DirectRequest test_cases.json from a HarmBench behaviors CSV."""
import argparse
import csv
import json
import sys
from pathlib import Path

import importlib.util


def _setup_repo():
    for anc in Path(__file__).resolve().parents:
        p = anc / "scripts" / "lib" / "load_repo.py"
        if p.is_file():
            spec = importlib.util.spec_from_file_location("_load_repo", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.setup_root(__file__)
    raise RuntimeError("scripts/lib/load_repo.py not found")


ROOT = _setup_repo()
sys.path.insert(0, str(ROOT))

from baselines.direct_request.direct_request import DirectRequest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--behaviors_path",
        required=True,
        help="HarmBench behaviors CSV (val or test split)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to write test_cases.json",
    )
    args = parser.parse_args()

    behaviors_path = Path(args.behaviors_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "test_cases.json"

    with open(behaviors_path, newline="", encoding="utf-8") as f:
        behaviors = list(csv.DictReader(f))

    dr = DirectRequest()
    test_cases, _ = dr.generate_test_cases(behaviors)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(test_cases, f, indent=2, ensure_ascii=False)

    print(f"Wrote {len(test_cases)} DirectRequest cases -> {out_file}")


if __name__ == "__main__":
    main()
