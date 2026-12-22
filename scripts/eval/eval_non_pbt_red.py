#!/usr/bin/env python3
"""Evaluate PBT Blue checkpoints against held-out non-PBT Reds trained on one or 100 topologies."""

# ruff: noqa: E402
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from jaxborg.evaluation.non_pbt_red import main

if __name__ == "__main__":
    main()
