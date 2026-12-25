"""Verify complete matched panels and report paired training-seed differences."""

import csv
import json
import sys
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean

from study import SEEDS, read_plan

ARMS = tuple(product((1, 100), (0, 1, 3)))
METRICS = (
    "reward reward_ria reward_lwf reward_asf action_cost impact_count green_lwf_count green_asf_count c i a".split()
)


def paired_results(root, plan, cases, *, check_matchup=None):
    arms = tuple(product((1, 100), (1, 3))) if "architecture" in plan else ARMS
    records = {}
    for f in sorted((root / "scores").glob("*.json")):
        entry = json.loads(f.read_bytes())
        p = entry["params"]
        if check_matchup is not None:
            check_matchup(p)
        panel = p["panel"]
        key = (panel, p["red_maps"], p["blue_seed"], p["red_seed"], p["blue_maps"], p["pool"])
        games = entry["games"]
        actual = {(g["layout"], g["seed"], g["role"], g["fingerprint"]) for g in games}
        expected_cases = (
            set(product([0], range(1000, 1120)))
            if panel == "familiar"
            else set(product(range(100, 110), range(1000, 1010)))
        )
        if (
            key in records
            or {(g["layout"], g["seed"]) for g in games} != expected_cases
            or not all(isfinite(g[k]) for g in games for k in METRICS)
            or len(games) != len(actual)
            or len(actual) != (120 if panel == "familiar" else 100)
            or actual != cases.setdefault(panel, actual)
            or p["revision"] != plan["revision"]
            or p["bank"] != plan["bank"]
        ):
            raise ValueError(f)
        records[key] = {k: mean(g[k] for g in games) for k in METRICS}
    expected = {
        (t, r, s, a, *arm) for t, r, s, a, arm in product(("familiar", "new"), (1, 100), SEEDS, SEEDS, arms) if s != a
    }
    if set(records) != expected:
        raise ValueError(
            f"Expected {len(expected)} matchups, found {len(records)}, missing {len(expected - set(records))}"
        )
    results = []
    for panel, red, metric in product(("familiar", "new"), (1, 100), METRICS):
        rows = []
        for s in SEEDS:
            scores = {(m, k): mean(records[panel, red, s, r, m, k][metric] for r in SEEDS if r != s) for m, k in arms}
            a, b, c, d = (scores[k] for k in ((1, 1), (1, 3), (100, 1), (100, 3)))
            rows.append(
                {
                    **{f"maps{m}_frozen{k}": scores[m, k] for m, k in arms},
                    "maps_given_one": c - a,
                    "maps_given_pool": d - b,
                    "pool_given_one": b - a,
                    "pool_given_many": d - c,
                    "maps_vs_pool": c - b,
                    "interaction": d - c - b + a,
                    **(
                        {}
                        if "architecture" in plan
                        else {
                            "one_vs_pure_100": c - scores[100, 0],
                            "pool_vs_pure_100": d - scores[100, 0],
                            "maps_given_pure": scores[100, 0] - scores[1, 0],
                        }
                    ),
                }
            )
        for contrast in rows[0]:
            v = [r[contrast] for r in rows]
            results.append(
                dict(
                    panel=panel,
                    red_maps=red,
                    metric=metric,
                    comparison=contrast,
                    mean=mean(v),
                    seed42=v[0],
                    seed100=v[1],
                    seed200=v[2],
                )
            )
    return results


def summarize(root, out):
    plan = read_plan(root)
    results = paired_results(root, plan, {})
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    count = 96 if "architecture" in plan else 144
    print(f"Verified {count} matchups and {count * 110:,} games", out)


if __name__ == "__main__":
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
