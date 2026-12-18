#!/usr/bin/env python3
"""Turn a benchmark-shaped CSV into one direct case per BehaviorID.

This is intentionally dependency-free.  The older generic DirectRequest
preparer imports HarmBench's attack stack, which pulls in optional Ray
dependencies that are unnecessary for plain utility datasets.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--behaviors_path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cases = {}
    with open(args.behaviors_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            behavior = row["Behavior"]
            if row.get("ContextString"):
                behavior = f"{row['ContextString']}\n\n---\n\n{behavior}"
            cases[row["BehaviorID"]] = [behavior]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(cases, handle, indent=2, ensure_ascii=False)
    print(f"Wrote {len(cases)} direct cases -> {args.output}")


if __name__ == "__main__":
    main()
