"""Continue and measure the six recorded flat Blue LSTM runs."""

import argparse
import json
import os
import shutil
import statistics
import tempfile
from pathlib import Path

import yaml
from evaluate import checkpoint, evaluate, only, read_json, tracked_run
from mlflow import MlflowClient
from prepare import clean_revision, sha256, write_json

from jaxborg.evaluation.capture_store import execution_files, load_records

HERE = Path(__file__).resolve().parent
DESIGN = read_json(HERE / "extension-plan.json")
TRIALS = [f"production-{width}-{seed}" for seed in DESIGN["training_seeds"] for width in DESIGN["widths"]]


def prepare_stage(root, parent, experiment, *, smoke):
    for folder in ("inputs", "evidence", "evaluations"):
        (root / folder).mkdir(parents=True)
    manifest = read_json(parent / "inputs/manifest.json")
    old_acceptance = read_json(parent / "smoke-verified.json")
    base_path = parent / "inputs/base-recipe.yaml"
    if sha256(base_path) != manifest["inputs"]["inputs/base-recipe.yaml"]:
        raise ValueError("Parent base recipe hash changed")
    base = yaml.safe_load(base_path.read_text())
    for key in ("train", "eval"):
        for name in base[key]["topology_bank"]:
            source = Path(name)
            relative = source.relative_to(parent)
            if sha256(source) != manifest["inputs"][str(relative)]:
                raise ValueError(f"Parent topology changed: {relative}")
            dest = root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
        base[key]["topology_bank"] = [str(root / Path(name).relative_to(parent)) for name in base[key]["topology_bank"]]
    (root / "inputs/base-recipe.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    shutil.copyfile(parent / "inputs/protocol.json", root / "inputs/protocol.json")
    shutil.copyfile(HERE / "extension-plan.json", root / "inputs/extension-plan.json")
    parents = {}
    update = DESIGN["smoke_updates" if smoke else "production_updates"][-1]
    for trial in TRIALS[:2] if smoke else TRIALS:
        parent_store = parent / "evidence" / trial
        records = load_records(parent_store)
        steps = DESIGN["parent_steps"]
        owner, _, _ = checkpoint(parent_store, records, trial, steps, manifest["runtime_revision"])
        state_id = owner["facts"][f"checkpoint_{steps}"]["value"]["training_state"]
        state = only(r for r in records if r["id"] == state_id and r["producer_id"] == owner["id"])
        store = root / "evidence" / trial
        for src in execution_files(parent_store, owner["id"]):
            dest = store / src.relative_to(parent_store)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        load_records(store)
        parents[trial] = {
            "attempt_id": owner["id"],
            "state_path": str(store / state["uri"]),
            "state_sha256": state["sha256"],
        }
        previous_recipe = parent / "inputs" / f"{trial}.yaml"
        if sha256(previous_recipe) != old_acceptance["production_recipe_sha256"][previous_recipe.name]:
            raise ValueError("Parent production recipe changed")
        recipe = yaml.safe_load(previous_recipe.read_text())
        for key in ("train", "eval"):
            recipe[key]["topology_bank"] = base[key]["topology_bank"]
        recipe["train"]["total_timesteps"] = update * DESIGN["steps_per_update"]
        # The 25M-spaced milestones arrive roughly every four GPU hours.
        recipe["jax"]["checkpoint_every_updates"] = 0
        path = root / "inputs" / previous_recipe.name
        path.write_text(yaml.safe_dump(recipe, sort_keys=False))
    write_json(
        root / "inputs/manifest.json",
        {
            "definition_revision": clean_revision(HERE),
            "runtime_revision": clean_revision(Path.cwd()),
            "parent_runtime_revision": manifest["runtime_revision"],
            "experiment_id": experiment.experiment_id,
            "artifact_location": experiment.artifact_location,
            "parents": parents,
            "inputs": {
                str(p.relative_to(root)): sha256(p) for p in sorted((root / "inputs").rglob("*")) if p.is_file()
            },
        },
    )


def prepare(root, parent):
    client = MlflowClient()
    name = os.environ["MLFLOW_EXPERIMENT_NAME"]
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment = client.get_experiment(client.create_experiment(name))
    if not experiment.artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("The extension requires the dedicated shared artifact service")
    prepare_stage(root, parent, experiment, smoke=False)
    prepare_stage(root / "smoke", parent, experiment, smoke=True)


def accept(root):
    smoke = root / "smoke"
    manifest = read_json(smoke / "inputs/manifest.json")
    client = MlflowClient()
    verified = {}
    steps = DESIGN["smoke_updates"][-1] * DESIGN["steps_per_update"]
    for trial in TRIALS[:2]:
        evidence = smoke / "evidence" / trial
        owner, model, _ = checkpoint(evidence, load_records(evidence), trial, steps, manifest["runtime_revision"])
        recipe = owner["facts"]["resolved_config"]["value"]
        if (
            recipe["resume"]["producer_attempt_id"] != manifest["parents"][trial]["attempt_id"]
            or recipe["resume_archive_sha256"] != manifest["parents"][trial]["state_sha256"]
            or recipe["planned_attempt_updates"] != 1
            or recipe["planned_attempt_environment_steps"] != DESIGN["steps_per_update"]
        ):
            raise ValueError("Smoke did not resume the exact parent state for one update")
        receipt = read_json(smoke / "evaluations" / trial / f"{steps}.json")
        train_run_id = tracked_run(client, manifest, owner["id"])
        eval_run_id = tracked_run(client, manifest, receipt["evaluation_attempt_id"])
        with tempfile.TemporaryDirectory() as temporary:
            downloaded = client.download_artifacts(train_run_id, f"evidence/{model['uri']}", temporary)
            if sha256(Path(downloaded)) != model["sha256"] or receipt["checkpoint_sha256"] != model["sha256"]:
                raise ValueError("Delivered checkpoint differs from the evaluated model")
        verified[trial] = {"training_run_id": train_run_id, "evaluation_run_id": eval_run_id, "checkpoint": model["id"]}
    write_json(root / "smoke-verified.json", verified)


def evaluation_row(root, trial, steps):
    path = root / "evaluations" / trial / f"{steps}.json"
    if not path.is_file():
        return None
    receipt = read_json(path)
    result = root / receipt["result_path"]
    if sha256(result) != receipt["result_sha256"]:
        raise ValueError("Retained evaluation hash mismatch")
    row = json.loads(only(result.read_text().splitlines()))
    cases = list(zip(row["per_episode_topology_fingerprints"], row["per_episode_seeds"], strict=True))
    if len(set(cases)) != len(cases) or len(cases) != len(row["per_episode"]) or len(cases) != 64:
        raise ValueError("Expected 64 matched evaluation cases")
    return receipt, cases, statistics.mean(row["per_episode"])


def analyze(root, parent):
    comparisons, absent = [], []
    manifest = read_json(root / "inputs/manifest.json")
    client = MlflowClient()
    for trial in TRIALS:
        original, prior_cases, baseline = evaluation_row(parent, trial, DESIGN["parent_steps"])
        if original["training_attempt_id"] != manifest["parents"][trial]["attempt_id"]:
            raise ValueError("Baseline evaluation must come from the continued parent")
        for update in DESIGN["production_updates"]:
            steps = update * DESIGN["steps_per_update"]
            result = evaluation_row(root, trial, steps)
            if result is None:
                absent.append({"trial": trial, "steps": steps})
                continue
            receipt, cases, score = result
            if cases != prior_cases or receipt["source_revision"] != manifest["runtime_revision"]:
                raise ValueError("Continuation must use the same evaluation cases and declared runtime")
            comparisons.append(
                {
                    "trial": trial,
                    "steps": steps,
                    "return": score,
                    "gain_from_50m": score - baseline,
                    "baseline": original,
                    "extension": receipt,
                    "training_run_id": tracked_run(client, manifest, receipt["training_attempt_id"]),
                }
            )
    print(json.dumps({"comparisons": comparisons, "missing": absent}, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("phase", choices=("prepare", "smoke-eval", "evaluate", "accept", "analyze"))
    parser.add_argument("trial")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, args.parent)
    elif args.phase == "accept":
        accept(args.root)
    elif args.phase == "analyze":
        analyze(args.root, args.parent)
    else:
        evaluate(args.root, args.phase, args.trial, design=DESIGN)
