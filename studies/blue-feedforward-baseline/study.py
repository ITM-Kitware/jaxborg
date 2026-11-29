"""Record a compute-matched CPU panel for the feedforward Blue baseline."""

import argparse
import copy
import json
import math
import os
import shutil
import statistics
import tempfile
from pathlib import Path

import yaml
from evaluate import checkpoint, evaluate, only, read_json, tracked_run, warm_seconds
from mlflow import MlflowClient
from prepare import clean_revision, sha256, write_json

from jaxborg.evaluation.capture_store import load_records
from jaxborg.experiment_records.core import validate_records

HERE = Path(__file__).resolve().parent
PROTOCOL = read_json(HERE / "protocol.json")
DESIGN = PROTOCOL["extensions"]["blue_feedforward_baseline"]["values"]


def steps_at(updates):
    return DESIGN["steps_per_update"] * updates


def stage(root, control):
    validate_records([PROTOCOL])
    read_manifest = control / "inputs/manifest.json"
    parent = read_json(read_manifest)
    runtime_revision = clean_revision(Path.cwd())
    if runtime_revision != parent["runtime_revision"]:
        raise ValueError("Feedforward and LSTM require the same trainer revision")
    client = MlflowClient()
    experiment_name = os.environ["MLFLOW_EXPERIMENT_NAME"]
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment = client.get_experiment(client.create_experiment(experiment_name))
    if not experiment.artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("Expected the dedicated shared MLflow artifact service")
    inputs = root / "inputs"
    inputs.mkdir(exist_ok=False)
    parent_recipe = control / "inputs/base-recipe.yaml"
    if sha256(parent_recipe) != parent["inputs"]["inputs/base-recipe.yaml"]:
        raise ValueError("Width-study base recipe differs from its recorded bytes")
    base = yaml.safe_load(parent_recipe.read_text())
    for section in ("train", "eval"):
        destinations = []
        for name in base[section]["topology_bank"]:
            source = Path(name)
            relative = source.relative_to(control)
            if sha256(source) != parent["inputs"][str(relative)]:
                raise ValueError(f"Control layout differs from recorded bytes: {relative}")
            destination = root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            destinations.append(str(destination))
        base[section]["topology_bank"] = destinations
    base["meta"]["name"] = "blue_feedforward_baseline"
    base["arch"] = {"name": "separate", "hidden_dim": 256, "hidden_layers": 2, "activation": "tanh"}
    base["jax"]["checkpoint_every_updates"] = 0
    (inputs / "base-recipe.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    smoke = copy.deepcopy(base)
    smoke["train"]["total_timesteps"] = steps_at(DESIGN["smoke_updates"][-1])
    (inputs / "smoke-ff-42.yaml").write_text(yaml.safe_dump(smoke, sort_keys=False))
    shutil.copyfile(HERE / "protocol.json", inputs / "protocol.json")
    write_json(
        inputs / "manifest.json",
        {
            "definition_revision": clean_revision(HERE),
            "runtime_revision": runtime_revision,
            "experiment_id": experiment.experiment_id,
            "tracking_uri": client.tracking_uri,
            "artifact_location": experiment.artifact_location,
            "control_manifest": str(read_manifest),
            "control_manifest_sha256": sha256(read_manifest),
            "inputs": {
                str(path.relative_to(root)): sha256(path) for path in sorted(inputs.rglob("*")) if path.is_file()
            },
        },
    )


def accept(root):
    manifest = read_json(root / "inputs/manifest.json")
    trial = "smoke-ff-42"
    last = DESIGN["smoke_updates"][-1]
    steps = steps_at(last)
    receipt = read_json(root / "evaluations" / trial / f"{steps}.json")
    evidence = root / "evidence" / trial
    owner, model, _ = checkpoint(evidence, load_records(evidence), trial, steps, manifest["runtime_revision"])
    client = MlflowClient()
    run_id = tracked_run(client, manifest, owner["id"])
    eval_run_id = tracked_run(client, manifest, receipt["evaluation_attempt_id"])
    with tempfile.TemporaryDirectory() as temporary:
        downloaded = client.download_artifacts(run_id, f"evidence/{model['uri']}", temporary)
        if sha256(Path(downloaded)) != model["sha256"] or receipt["checkpoint_sha256"] != model["sha256"]:
            raise ValueError("Downloaded checkpoint differs from the evaluated weights")
    elapsed = warm_seconds(evidence, owner["id"], last)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid warm update time")
    inputs = root / "inputs"
    base = yaml.safe_load((inputs / "base-recipe.yaml").read_text())
    updates = DESIGN["production_updates"][-1]
    hours = elapsed * updates / 3600
    stride = max(1, round(4 * 3600 / elapsed)) if hours > 4 else 0
    base["train"]["total_timesteps"] = steps_at(updates)
    base["jax"]["checkpoint_every_updates"] = stride
    recipes = {}
    for seed in DESIGN["training_seeds"]:
        path = inputs / f"production-ff-{seed}.yaml"
        with path.open("x") as stream:
            yaml.safe_dump(base, stream, sort_keys=False)
        recipes[path.name] = sha256(path)
    write_json(
        root / "smoke-verified.json",
        {
            "training_run_id": run_id,
            "evaluation_run_id": eval_run_id,
            "measured_seconds_per_update": elapsed,
            "predicted_training_hours": hours,
            "checkpoint_stride": stride,
            "production_recipes": recipes,
        },
    )


def measurement(root, trial, steps, expected_revision):
    receipt_path = root / "evaluations" / trial / f"{steps}.json"
    if not receipt_path.is_file():
        return None
    receipt = read_json(receipt_path)
    if receipt["trial"] != trial or receipt["steps"] != steps or receipt["source_revision"] != expected_revision:
        raise ValueError("Receipt does not belong to the declared runtime, trial and step")
    result = root / receipt["result_path"]
    if sha256(result) != receipt["result_sha256"]:
        raise ValueError("Evaluation artifact differs from its recorded hash")
    row = json.loads(only(result.read_text().splitlines()))
    panel = list(zip(row["per_episode_topology_fingerprints"], row["per_episode_seeds"], strict=True))
    returns = row["per_episode"]
    if len(panel) != 64 or len(set(panel)) != 64 or len(returns) != 64:
        raise ValueError("Expected a complete 64-case production panel")
    itr = steps // DESIGN["steps_per_update"]
    evidence = root / "evidence" / trial
    attempt_id = receipt["training_attempt_id"].rsplit(":", 1)[-1]
    observations = evidence / "attempts" / attempt_id / "updates"
    first = read_json(observations / "1.json")["wall_time_s"]
    last = read_json(observations / f"{itr}.json")["wall_time_s"]
    return {
        "panel": panel,
        "return": statistics.mean(returns),
        "warm_steps_per_second": (steps - DESIGN["steps_per_update"]) / (last - first),
        "receipt": receipt,
    }


def analyze(root, control):
    manifest = read_json(root / "inputs/manifest.json")
    control_manifest = control / "inputs/manifest.json"
    if sha256(control_manifest) != manifest["control_manifest_sha256"]:
        raise ValueError("The selected LSTM control manifest changed")
    comparisons, incomplete = [], []
    for update in DESIGN["production_updates"]:
        for seed in DESIGN["training_seeds"]:
            steps = steps_at(update)
            revision = manifest["runtime_revision"]
            ff = measurement(root, f"production-ff-{seed}", steps, revision)
            lstm = measurement(control, f"production-256-{seed}", steps, revision)
            if ff is None or lstm is None:
                incomplete.append(
                    {"seed": seed, "steps": steps, "feedforward": ff is not None, "lstm": lstm is not None}
                )
                continue
            if ff.pop("panel") != lstm.pop("panel"):
                raise ValueError("Feedforward and LSTM scored different episode cases")
            comparisons.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "feedforward": ff,
                    "lstm": lstm,
                    "feedforward_minus_lstm": ff["return"] - lstm["return"],
                }
            )
    print(json.dumps({"pairs": comparisons, "missing": incomplete}, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("phase", choices=("prepare", "smoke-eval", "evaluate", "accept", "analyze"))
    parser.add_argument("trial")
    args = parser.parse_args()
    if args.phase == "prepare":
        stage(args.root, args.control)
    elif args.phase == "accept":
        accept(args.root)
    elif args.phase == "analyze":
        analyze(args.root, args.control)
    else:
        evaluate(args.root, args.phase, args.trial, design=DESIGN)
