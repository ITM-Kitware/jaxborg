"""Rebuild the fixed seed-100 contrasts from six matched cell records."""

from __future__ import annotations

import argparse
import itertools
import math
import random
from pathlib import Path
from statistics import mean, quantiles

from run import read, stage_cells, trial_id, write


def load_cells(root, protocol):
    values = protocol["extensions"]["topology_bank_followup"]["values"]
    plan = values["plan"]
    panel = values["panels"]["production"]
    layouts = [Path(item["path"]).name for item in panel["layouts"]]
    expected_cases = set(itertools.product(layouts, panel["episode_roots"]))
    results = {}
    selection = {}
    from jaxborg.evaluation.capture_store import load_records

    records = load_records(root / "evidence")
    for blue, opponent in stage_cells(plan, "production"):
        trial = trial_id("production", blue, opponent)
        result = read(root / "results" / f"{trial}.json")
        expected = {
            "trial": trial,
            "blue": blue,
            "opponent": opponent,
            "stage": "production",
            "evaluator_revision": values["evaluator_revision"],
        }
        if any(result.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Unexpected result identity for {trial}")
        attempts = [
            record
            for record in records
            if record["kind"] == "attempt" and record["trial_id"] == trial and record["status"] == "succeeded"
        ]
        if [attempt["id"] for attempt in attempts] != [result["evaluation_attempt"]]:
            raise ValueError(f"Expected one successful attempt matching the selection for {trial}")
        cases = {(layout, seed): reward for layout, seed, reward, _ in result["cases"]}
        if len(result["cases"]) != len(expected_cases) or cases.keys() != expected_cases:
            raise ValueError(f"Incomplete or duplicate case panel for {trial}")
        if any(steps != 500 or not math.isfinite(reward) for _, _, reward, steps in result["cases"]):
            raise ValueError(f"Invalid scored episode for {trial}")
        results[blue, opponent] = cases
        selection[trial] = result["evaluation_attempt"]
    return plan, panel, layouts, results, selection


def reconstruct(root, protocol):
    plan, panel, layouts, results, selection = load_cells(root, protocol)
    opponents = plan["opponents"]
    roots = panel["episode_roots"]
    bootstrap = plan["production"]["bootstrap"]
    rng = random.Random(bootstrap["seed"])
    draws = [rng.choices(layouts, k=len(layouts)) for _ in range(bootstrap["draws"])]

    def compare(left, right, selected):
        by_layout = {
            layout: mean(
                results[left, opponent][layout, seed] - results[right, opponent][layout, seed]
                for opponent in selected
                for seed in roots
            )
            for layout in layouts
        }
        sampled = [mean(by_layout[layout] for layout in draw) for draw in draws]
        percentiles = quantiles(sampled, n=1000, method="inclusive")
        return {
            "mean_difference": mean(by_layout.values()),
            "layout_bootstrap_95": [percentiles[24], percentiles[974]],
            "layout_differences": by_layout,
        }

    comparisons = {}
    for left, right in (("bank-a", "bank-b"), ("bank-a", "fresh"), ("bank-b", "fresh")):
        comparisons[f"{left}-minus-{right}"] = {
            **{opponent: compare(left, right, [opponent]) for opponent in opponents},
            "equal_opponent_mean": compare(left, right, opponents),
        }
    return {
        "source_protocol": protocol["id"],
        "training_seed": plan["training_seed"],
        "evaluations": selection,
        "layout_count": len(layouts),
        "episode_roots_per_layout": len(roots),
        "episodes": sum(map(len, results.values())),
        "means": {f"{blue}-{opponent}": mean(scores.values()) for (blue, opponent), scores in results.items()},
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write(args.output, reconstruct(args.root, read(args.root / "inputs/protocol.json")))


if __name__ == "__main__":
    main()
