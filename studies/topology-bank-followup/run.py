"""Prepare and run matched evaluations of retained Blue policies."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plan.json"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def archive_protocol(directory):
    return read(directory / "inputs/protocol.json")["extensions"]["stock_layout_bank"]["values"]


def policy(root, item, steps):
    source = root / item["study"] / "evidence"
    records = read(source / "attempts" / item["attempt"] / "terminal.json")
    by_id = {record["id"]: record for record in records}
    (attempt,) = [r for r in records if r["kind"] == "attempt"]
    if attempt["status"] != "succeeded" or attempt["trial_id"] != item["trial"]:
        raise ValueError(f"Unexpected retained training attempt for {item['trial']}")
    facts = attempt["facts"]
    checkpoint = facts[f"checkpoint_{steps}"]["value"]
    freeze = facts["frozen_policy_verification"]["value"]
    if checkpoint["environment_steps"] != steps or not freeze["unchanged"] or "red" not in freeze:
        raise ValueError(f"Unexpected budget or frozen opponent for {item['trial']}")
    result = {
        "attempt": attempt["id"],
        "source_revision": facts["source_revision"]["value"],
        "frozen_opponent": freeze["red"],
    }
    for role in ("model", "sidecar"):
        record = by_id[checkpoint[role]]
        path = (source / record["uri"]).resolve()
        identity = digest(path)
        if not path.is_relative_to(source.resolve()) or identity != record["sha256"]:
            raise ValueError(f"Archived {role} differs from its record for {item['trial']}")
        result[role] = {"path": str(path), "sha256": identity, "artifact": record["id"]}
    if result["model"]["sha256"] != item["sha256"]:
        raise ValueError(f"Archived Blue checkpoint differs from the plan for {item['trial']}")
    return result


def stage_cells(plan, stage):
    if stage == "pilot":
        return [(plan["pilot"]["blue"], plan["pilot"]["opponent"])]
    return list(itertools.product(plan["blue_inputs"], plan["opponents"]))


def trial_id(stage, blue, opponent):
    return f"{stage}-{blue}-{opponent}"


def prepare(root, old, revision, bindings):
    from jaxborg.evaluation.cia.fixed_topology import canonical_topology_fingerprint

    from jaxborg.checkpoint import sidecar_path
    from jaxborg.experiment_records.core import validate_records
    from jaxborg.scenarios.cc4.topology_cli import export_generated

    plan = read(PLAN)
    specs = read(bindings)
    if set(specs) != set(plan["blue_inputs"]):
        raise ValueError("Input bindings must name each declared Blue condition exactly once")
    blue = {label: policy(old, specs[label], plan["training_steps"]) for label in plan["blue_inputs"]}
    if len({json.dumps(item["frozen_opponent"], sort_keys=True) for item in blue.values()}) != 1:
        raise ValueError("Training attempts used different frozen opponent state")
    studies = list(dict.fromkeys(old / specs[label]["study"] for label in plan["blue_inputs"]))
    original, replication = [archive_protocol(study) for study in studies]
    for key in ("evaluation_reds", "episode_seeds", "layouts", "training_red_sha256"):
        if original[key] != replication[key]:
            raise ValueError(f"Archive panels differ at {key}")
    opponents = {}
    for label in plan["opponents"]:
        previous = original["evaluation_reds"][label]
        model = Path(previous["path"]).resolve()
        if digest(model) != previous["sha256"]:
            raise ValueError(f"Archived evaluation opponent {label} differs from its record")
        sidecar = sidecar_path(model).resolve()
        opponents[label] = {
            "model": {"path": str(model), "sha256": previous["sha256"]},
            "sidecar": {"path": str(sidecar), "sha256": digest(sidecar)},
        }
    if len({item["model"]["sha256"] for item in opponents.values()}) != len(opponents):
        raise ValueError("Retained evaluation opponents are not distinct")

    old_fingerprints = {item["fingerprint"] for item in original["layouts"]}
    old_seeds = {item["seed"] for item in original["layouts"]}
    for study in studies:
        bank = study / "layout-cache"
        files = sorted(bank.rglob("*.npz"))
        if len(files) != 100:
            raise ValueError(f"Expected the retained bank of 100 snapshots in {bank}")
        old_fingerprints.update(canonical_topology_fingerprint(path) for path in files)
    old_seeds.update(range(100))
    old_seeds.update(item["seed"] for item in replication["training_layouts"])

    layout_root = root / "inputs/layouts"
    layout_root.mkdir()
    panels = {}
    trials = []
    used_roots = set(original["episode_seeds"])
    for stage in ("pilot", "production"):
        declared = plan[stage]
        seeds = declared["layout_seeds"]
        roots = declared["episode_roots"]
        if old_seeds.intersection(seeds) or used_roots.intersection(roots):
            raise ValueError(f"{stage} overlaps a retained seed range")
        used_roots.update(roots)
        layouts = []
        for seed in seeds:
            path = layout_root / f"seed-{seed}.npz"
            export_generated(seed, path)
            fingerprint = canonical_topology_fingerprint(path)
            if fingerprint in old_fingerprints:
                raise ValueError(f"Stock layout {seed} duplicates a retained layout")
            old_fingerprints.add(fingerprint)
            layouts.append({"seed": seed, "path": str(path), "sha256": digest(path), "fingerprint": fingerprint})
        panels[stage] = {"layouts": layouts, "episode_roots": roots}
        trials.extend(
            {
                "id": trial_id(stage, label, opponent),
                "condition_id": trial_id(stage, label, opponent),
                "replicate_id": "training-seed-100",
                "matched_unit_id": None,
            }
            for label, opponent in stage_cells(plan, stage)
        )
    protocol = {
        "schema_version": 1,
        "kind": "protocol",
        "id": root.name,
        "study_id": plan["study_id"],
        "revision": "1",
        "selection_rule": "explicit",
        "required_facts": {"attempt": [], "evaluation": []},
        "metric_definitions": [
            {
                "name": "blue_return",
                "unit": "score",
                "direction": "higher",
                "aggregation": "mean",
                "sampling_unit": "episode conditional on frozen policies and layout",
                "uncertainty": "Paired resampling of evaluation layouts at one selected training seed.",
            }
        ],
        "trials": trials,
        "extensions": {
            "topology_bank_followup": {
                "schema_version": 1,
                "source": "studies/topology-bank-followup/plan.json",
                "values": {
                    "plan": plan,
                    "plan_sha256": digest(PLAN),
                    "bindings_sha256": digest(bindings),
                    "evaluator_revision": revision,
                    "blue": blue,
                    "opponents": opponents,
                    "panels": panels,
                },
            }
        },
    }
    validate_records([protocol])
    write(root / "inputs/protocol.json", protocol)


def check_runtime(revision):
    root = HERE.parents[1]
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != revision:
        raise ValueError("Running evaluator differs from the declared revision")
    status = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=all"], text=True
    )
    if status:
        raise ValueError("Run the evaluator from a clean checkout")


def evaluate(root, stage, index, revision):
    from jaxborg.evaluation.joint_capture import run_matchup

    from jaxborg.scenarios.cc4.game_variant import GameVariant

    protocol = read(root / "inputs/protocol.json")
    values = protocol["extensions"]["topology_bank_followup"]["values"]
    if revision != values["evaluator_revision"] or digest(PLAN) != values["plan_sha256"]:
        raise ValueError("Execution protocol differs from the retained source")
    if not 0 <= index < len(stage_cells(values["plan"], stage)):
        raise ValueError("No declared matchup at this array index")
    label, opponent = stage_cells(values["plan"], stage)[index]
    trial = trial_id(stage, label, opponent)
    output = root / "results" / f"{trial}.json"
    if output.exists():
        raise FileExistsError(output)
    blue = values["blue"][label]
    red = values["opponents"][opponent]
    panel = values["panels"][stage]
    for entry in (blue["model"], blue["sidecar"], red["model"], red["sidecar"], *panel["layouts"]):
        if digest(Path(entry["path"])) != entry["sha256"]:
            raise ValueError(f"Resolved input differs from the protocol: {entry['path']}")
    started = time.monotonic()
    capture, result = run_matchup(
        blue["model"]["path"],
        red["model"]["path"],
        root=root / "evidence",
        protocol=protocol,
        trial_id=trial,
        expected_revision=revision,
        variant=GameVariant(name="cc4_stock", cage4_enhanced_obs=True),
        seeds=panel["episode_roots"],
        topology_path=[item["path"] for item in panel["layouts"]],
        deterministic=False,
        entrypoint=Path(__file__),
        source_roots=(HERE,),
        overrides={
            "blue_label": label,
            "opponent": opponent,
            "stage": stage,
            "study_base": values["plan"]["study_base"],
        },
    )
    cases = [
        [Path(path).name, seed, reward, steps]
        for path, seed, reward, steps in zip(
            result.episode_topology_paths, result.episode_seeds, result.blue_returns, result.episode_steps, strict=True
        )
    ]
    expected = {(Path(layout["path"]).name, seed) for layout in panel["layouts"] for seed in panel["episode_roots"]}
    if len(cases) != len(expected) or {(name, seed) for name, seed, _, _ in cases} != expected:
        raise ValueError("Result differs from the matched case panel")
    if any(not math.isfinite(reward) or steps != 500 for _, _, reward, steps in cases):
        raise ValueError("Expected finite returns and 500 transitions per episode")
    write(
        output,
        {
            "trial": trial,
            "stage": stage,
            "blue": label,
            "opponent": opponent,
            "evaluation_attempt": capture.attempt_id,
            "evaluator_revision": revision,
            "wall_seconds": time.monotonic() - started,
            "cases": cases,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "pilot", "production"))
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--archive", type=Path, help="Shared parent directory of the source studies")
    parser.add_argument("--bindings", type=Path, help="JSON mapping from Blue conditions to checkpoint records")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    check_runtime(args.revision)
    root = args.root.resolve()
    if args.mode == "prepare":
        if args.archive is None or args.bindings is None:
            parser.error("prepare requires --archive and --bindings")
        prepare(root, args.archive, args.revision, args.bindings)
    else:
        evaluate(root, args.mode, args.index, args.revision)


if __name__ == "__main__":
    main()
