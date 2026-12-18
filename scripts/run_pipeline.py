#!/usr/bin/env python
"""Backward-compatible wrapper -> scripts/harmbench/run_pipeline.py"""
import runpy
import sys
from pathlib import Path

target = Path(__file__).resolve().parent / "harmbench/run_pipeline.py"
sys.argv[0] = str(target)
runpy.run_path(str(target), run_name="__main__")
