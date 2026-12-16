#!/usr/bin/env python3
"""Backfill missing H-MARL checkpoint curves for a saved Blue-only PBT run."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from jaxborg.checkpoint import read_sidecar  # noqa: E402
from jaxborg.evaluation.checkpoint_scripted_reds import (  # noqa: E402
    CheckpointScriptedRedsSettings,
    run_checkpoint_scripted_reds,
)
from jaxborg.scenarios.cc4.hmarl_reds import HMARL_REDS  # noqa: E402


def _attach_per_red(run_id, metrics, *, step):
    from jaxborg.mlflow_setup import attach_eval_metrics

    # The original suite owns the aggregate mean and worst reward curves.
    per_red = {
        key: value for key, value in metrics.items() if not key.startswith("eval.checkpoint_scripted_reds.blue.")
    }
    attach_eval_metrics(run_id, per_red, step=step)


def _complete(path, run_id, expected):
    try:
        with path.open() as stream:
            rows = map(json.loads, stream)
            observed = {(row["checkpoint_step"], row["eval_red"]) for row in rows if row["train_run_id"] == run_id}
    except (json.JSONDecodeError, KeyError, TypeError):
        return False
    return expected <= observed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Final Blue PBT model bundle")
    model = parser.parse_args(argv).model.expanduser().resolve()
    if not model.is_file() or not model.name.startswith("model_"):
        parser.error(f"Expected a final model bundle at {model}")
    recipe = copy.deepcopy(read_sidecar(model))
    train = recipe["train"]
    settings = CheckpointScriptedRedsSettings.from_recipe(recipe)
    if train.get("teams") != "blue" or not train.get("opponent_population"):
        parser.error("Expected a Blue-only PBT run")
    missing = [red for red in HMARL_REDS[1:] if red not in settings.reds]
    if not missing:
        print(f"Already configured for H-MARL checkpoint evaluation: {model}")
        return
    if not settings.enabled or not settings.every_steps:
        parser.error("Expected a saved checkpoint_scripted_reds schedule with every_steps")
    run = recipe["run"]
    steps = set(range(settings.every_steps, run["total_steps"] + 1, settings.every_steps))
    if settings.include_final:
        steps.add(run["total_steps"])
    expected = {(step, red) for step in steps for red in missing}
    exp_dir = model.parents[2]
    prefix = f"{model.stem.removeprefix('model_')}_checkpoint_hmarl_reds_"
    for path in (exp_dir / "eval").glob(f"{prefix}*.jsonl"):
        if _complete(path, run["train_run_id"], expected):
            print(f"Reusing H-MARL checkpoint evaluation: {path}")
            return

    os.environ["JAXBORG_EXP_DIR"] = str(exp_dir)
    recipe["eval"]["checkpoint_scripted_reds"]["reds"] = missing
    timestamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1_000_000_000:09d}"
    output = exp_dir / "eval" / f"{prefix}{timestamp}.jsonl"
    run_checkpoint_scripted_reds(model, recipe, output=output, attach_metrics_fn=_attach_per_red)
    if not _complete(output, run["train_run_id"], expected):
        raise RuntimeError(f"Incomplete H-MARL checkpoint evaluation in {output}")


if __name__ == "__main__":
    main()
