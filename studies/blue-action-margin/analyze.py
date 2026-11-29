"""Summarize complete paired score and Blue decision evidence."""

import argparse
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent


def paired_interval(rows):
    by_root = {}
    for seed, delta in rows:
        by_root.setdefault(seed, []).append(delta)
    root_means = [statistics.mean(group) for group in by_root.values()]
    if len(root_means) < 2:
        return None
    rng = random.Random(27110)
    draws = [statistics.mean(rng.choices(root_means, k=len(root_means))) for _ in range(4000)]
    limits = statistics.quantiles(draws, n=1000, method="inclusive")
    return [limits[24], limits[974]]


def summarize(group):
    decisions = sum(row["genuine_decisions"] for row in group)
    repeats = sum(row["repeat_count"] for row in group)
    opportunities = sum(row["repeat_opportunities"] for row in group)
    return {
        "episodes": len(group),
        "mean_blue_return": statistics.mean(row["blue_return"] for row in group),
        "mean_reward_components": {
            name: statistics.mean(row["reward_components"][name] for row in group)
            for name in group[0]["reward_components"]
        },
        "mean_unique_targets_per_agent": statistics.mean(
            count for row in group for count in row["unique_target_hosts_by_agent"]
        ),
        "repeat_rate": repeats / opportunities,
        "low_margin_rate": sum(row["low_margin_decisions"] for row in group) / decisions,
    }


def analyze(root, stage):
    manifest = json.loads((root / "inputs" / "manifest.json").read_text())
    design = json.loads((HERE / "design.json").read_text())
    plan = manifest[stage]
    count = len(plan["seeds"]) * len(plan["topologies"])
    policies = design["checkpoints"][:1] if stage == "smoke" else design["checkpoints"]
    report = {"expected_pairs_per_policy": count, "policies": {}, "missing_trials": []}
    for model in policies:
        result = {"modes": {}, "paired_returns": {}, "mlflow_runs": {}}
        report["policies"][model] = result
        observations = {}
        for mode in design["modes"]:
            trial_id = f"{stage}-{model}-{mode}"
            path = root / "results" / f"{trial_id}.json"
            if not path.is_file():
                report["missing_trials"].append(trial_id)
                continue
            raw = json.loads(path.read_text())
            group = raw["episodes"]
            pairs = {(row["topology_fingerprint"], row["seed"]): row for row in group}
            if (
                raw["trial"] != trial_id
                or len(group) != len(pairs)
                or len(pairs) != count
                or {seed for _, seed in pairs} != set(plan["seeds"])
                or len({topology for topology, _ in pairs}) != len(plan["topologies"])
                or any(row["steps"] != design["horizon"] for row in group)
            ):
                raise ValueError(f"Incomplete, duplicate or changed episode panel: {trial_id}")
            result["modes"][mode] = summarize(group)
            result["mlflow_runs"][mode] = raw["mlflow_run_id"]
            observations[mode] = pairs
        for left, right in (("margin", "argmax"), ("margin", "sampled"), ("sampled", "argmax")):
            if left not in observations or right not in observations:
                continue
            first, second = observations[left], observations[right]
            if first.keys() != second.keys():
                raise ValueError("Compared modes do not have identical case keys")
            deltas = [(key[1], first[key]["blue_return"] - second[key]["blue_return"]) for key in sorted(first)]
            result["paired_returns"][f"{left}_minus_{right}"] = {
                "mean": statistics.mean(delta for _, delta in deltas),
                "paired_root_bootstrap_95": paired_interval(deltas),
            }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--stage", choices=("smoke", "formal"), required=True)
    args = parser.parse_args()
    summary = analyze(args.root, args.stage)
    content = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    with (args.root / "results" / f"{args.stage}-summary.json").open("x") as stream:
        stream.write(content)
    print(content, end="")
    if summary["missing_trials"]:
        raise SystemExit("The specified panel is incomplete")
