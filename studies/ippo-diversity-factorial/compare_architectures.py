"""Check the training inputs and compare complete, case-matched architecture panels."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

from study import ARCHITECTURES, PILOT, SEEDS, sha, sidecar
from summarize import paired_results

BASELINE = "7d7709646293cb8725c7280b40358b72926d8512"
TRAINING = "1476dc94a253eefe9aa6cfeffc5887c85bcd4744"
INPUTS = Path(__file__).with_name("architecture-inputs.json")
COLUMNS = tuple(f"seed{x}" for x in SEEDS)


def read(path):
    return json.loads(path.read_bytes())


def check_inputs(root, architecture, *, check_files):
    reference = read(INPUTS)
    plan = read(root / "plan.json")
    bank = read(root / "bank.json")
    baseline = architecture == "ippo"
    if (
        plan.get("architecture", "ippo") != architecture
        or plan["revision"] != (BASELINE if baseline else TRAINING)
        or plan["bank"] != sha(root / "bank.json")
        or plan["pilot"] != PILOT
        or plan["final"] != 1458
        or plan["window"] != (70 if baseline else 35)
    ):
        raise ValueError(f"Wrong protocol or revision in {root}")
    models = {}
    for group in ("frozen", "controls", "test"):
        for item in bank[group]:
            key = f"{group}-{item['maps']}-{item['seed']}"
            if key in models:
                raise ValueError(key)
            models[key] = dict(model=item["sha256"], recipe=item["sidecar_sha256"])
            if check_files:
                model = Path(item["path"])
                if models[key] != dict(model=sha(model), recipe=sha(sidecar(model))):
                    raise ValueError(model)
    if models != reference["models"]:
        raise ValueError(f"Checkpoint or sidecar mismatch in {root}")
    if not baseline:
        spec = root / "architecture.json"
        if sha(spec) != plan["inputs"] or read(spec) != dict(blue=architecture, layouts=reference["layouts"]):
            raise ValueError(spec)
        if check_files:
            for name, digest in reference["layouts"].items():
                if sha(root / "layouts" / name) != digest:
                    raise ValueError(name)
    for task, (seed, maps, size) in zip(plan["tasks"], product(SEEDS, (1, 100), (1, 3)), strict=True):
        single = SEEDS[(SEEDS.index(seed) + 1) % len(SEEDS)]
        if (
            (task["seed"], task["maps"], task["pool"]) != (seed, maps, size)
            or task["red_seeds"] != ([single] if size == 1 else list(SEEDS))
            or task["sha256"] != sha(root / "recipes" / task["recipe"])
        ):
            raise ValueError(task["recipe"])
    return plan, bank


def estimates(root, architecture, cases):
    plan, bank = check_inputs(root, architecture, check_files=False)
    reds = {(r["maps"], r["seed"]): (r["sha256"], r["run_id"]) for r in bank["test"]}
    blues = {(b["maps"], 0, b["seed"]): (b["sha256"], b["run_id"]) for b in bank["controls"]}
    for index, task in enumerate(plan["tasks"]):
        record = read(root / "states" / f"{index}-{PILOT}.json")
        if (
            record["revision"] != plan["revision"]
            or record["tag"] != task["tag"]
            or record["update"] != PILOT
            or record["steps"] != PILOT * 48000
        ):
            raise ValueError(task["tag"])
        blues[task["maps"], task["pool"], task["seed"]] = record["model_sha256"], record["run_id"]

    def check_matchup(p):
        if (
            (p["blue_sha256"], p["blue_run"]) != blues[p["blue_maps"], p["pool"], p["blue_seed"]]
            or (p["red_sha256"], p["red_run"]) != reds[p["red_maps"], p["red_seed"]]
            or p["sampled"] is not True
            or p["backend"] != "gpu"
            or p["batch"] != 120
        ):
            raise ValueError(f"Policy or sampling mismatch in {root}")

    rows = paired_results(root, plan, cases, check_matchup=check_matchup)
    with (root / "summary.csv").open(newline="") as f:
        if list(csv.DictReader(f)) != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError(f"Rebuilt results differ from {root / 'summary.csv'}")
    return {(r["panel"], r["metric"], r["comparison"], r["red_maps"]): tuple(r[k] for k in COLUMNS) for r in rows}


def compare(roots, output):
    cases = {}
    groups = {name: estimates(path, name, cases) for name, path in roots.items()}
    primary = groups["mappo"].keys()
    if any(groups[name].keys() != primary for name in ARCHITECTURES) or not primary <= groups["ippo"].keys():
        raise ValueError("Incomplete set of contrasts")
    rows = []
    for panel, metric, comparison, red_maps in sorted(primary):
        if red_maps != 1:
            continue
        for red in (1, 100, "equal"):
            values = {}
            for name, group in groups.items():
                by_red = [group[panel, metric, comparison, n] for n in (1, 100) if red in (n, "equal")]
                values[name] = tuple(map(mean, zip(*by_red, strict=True)))
            for name, ref in [
                *((n, "") for n in groups),
                *((n, "ippo") for n in ARCHITECTURES),
                ("mappo-lstm", "mappo"),
                ("mappo-lstm", "ippo-lstm"),
            ]:
                v = values[name]
                if ref:
                    v = tuple(a - b for a, b in zip(v, values[ref], strict=True))
                rows.append(
                    dict(
                        panel=panel,
                        metric=metric,
                        comparison=comparison,
                        red_maps=red,
                        blue=name,
                        subtract=ref,
                        mean=mean(v),
                        **dict(zip(COLUMNS, v, strict=True)),
                    )
                )
    with output.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("architecture", choices=ARCHITECTURES)
    verify.add_argument("root", type=Path)
    report = commands.add_parser("compare")
    for name in ("ippo", *ARCHITECTURES):
        report.add_argument(f"--{name}", dest=name, required=True, type=Path)
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "verify":
        check_inputs(args.root, args.architecture, check_files=True)
        print(f"Verified {args.architecture} inputs and training plan")
    else:
        compare({name: vars(args)[name] for name in ("ippo", *ARCHITECTURES)}, args.output)


if __name__ == "__main__":
    main()
