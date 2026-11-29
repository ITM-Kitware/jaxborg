"""Prepare and verify the frozen layout bank and paired recipes."""

import argparse
import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import yaml
from mlflow import MlflowClient

from jaxborg.experiment_records.core import validate_records

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
DESIGN = PROTOCOL["extensions"]["blue_lstm_width"]["values"]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def clean_revision(root):
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=root):
        raise ValueError(f"Expected a clean checkout at {root}")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def prepare(root, runtime, previous):
    validate_records([PROTOCOL])
    definition_revision = clean_revision(HERE)
    runtime_revision = clean_revision(runtime)
    prior_manifest = previous / "inputs/manifest.json"
    previous_inputs = json.loads(prior_manifest.read_text())["input_sha256"]
    client = MlflowClient()
    name = "jaxborg/blue-lstm-width"
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment = client.get_experiment(client.create_experiment(name))
    if not experiment.artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("Expected the shared JAXborg MLflow artifact service")

    inputs = root / "inputs"
    inputs.mkdir(exist_ok=False)
    base = yaml.safe_load((HERE / "recipe.yaml").read_text())
    for section, count in (("train", DESIGN["training_layouts"]), ("eval", DESIGN["evaluation_layouts"])):
        snapshots = []
        for index in range(count):
            name = f"inputs/topologies/{section}/snapshot-{index:03d}.npz"
            source = previous / name
            if sha256(source) != previous_inputs[name]:
                raise ValueError(f"Layout snapshot changed: {source}")
            destination = root / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            snapshots.append(str(destination))
        base[section]["topology_bank"] = snapshots

    for trial in PROTOCOL["trials"]:
        phase, width, _ = trial["id"].split("-")
        if phase == "smoke":
            save_recipe(inputs, trial["id"], base, int(width), DESIGN["smoke_updates"][-1], 0)
    (inputs / "base-recipe.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    shutil.copyfile(HERE / "protocol.json", inputs / "protocol.json")
    write_json(
        inputs / "manifest.json",
        {
            "definition_revision": definition_revision,
            "runtime_revision": runtime_revision,
            "previous_layout_manifest": str(prior_manifest),
            "previous_layout_manifest_sha256": sha256(prior_manifest),
            "experiment_id": experiment.experiment_id,
            "tracking_uri": client.tracking_uri,
            "artifact_location": experiment.artifact_location,
            "inputs": {
                str(path.relative_to(root)): sha256(path) for path in sorted(inputs.rglob("*")) if path.is_file()
            },
        },
    )


def save_recipe(inputs, trial, base, width, updates, recovery_stride):
    effective = copy.deepcopy(base)
    effective["arch"]["hidden_dim"] = width
    effective["train"]["total_timesteps"] = DESIGN["steps_per_update"] * updates
    effective["jax"]["checkpoint_every_updates"] = recovery_stride
    with (inputs / f"{trial}.yaml").open("x") as stream:
        yaml.safe_dump(effective, stream, sort_keys=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.runtime, args.previous)
