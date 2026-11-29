"""Prepare, evaluate, and verify the matched Blue previous-action study."""

import argparse
import copy
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from mlflow import MlflowClient
from safetensors.numpy import load_file

from jaxborg.evaluation.capture_store import load_records
from jaxborg.experiment_records.core import validate_records
from jaxborg.scenarios.cc4.game_variant import GameVariant

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
DESIGN = PROTOCOL["extensions"]["blue_action_feedback"]["values"]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, result):
    with path.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def only(rows):
    items = list(rows)
    if len(items) != 1:
        raise ValueError(f"Expected exactly one selected record, found {len(items)}")
    return items[0]


def prepare(root, parent):
    validate_records([PROTOCOL])
    client = MlflowClient()
    name = os.environ["MLFLOW_EXPERIMENT_NAME"]
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment = client.get_experiment(client.create_experiment(name))
    if not experiment.artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("Expected the dedicated JAXborg MLflow artifact service")

    out = root / "inputs"
    out.mkdir(exist_ok=False)
    recorded = read(parent / "inputs/manifest.json")
    accepted = read(parent / "smoke-verified.json")
    source = parent / "inputs/production-512-42.yaml"
    if digest(source) != accepted["production_recipe_sha256"][source.name]:
        raise ValueError("Width-study reference recipe changed")
    base = yaml.safe_load(source.read_text())
    base["meta"]["name"] = "blue_action_feedback"
    for section in ("train", "eval"):
        paths = []
        for name in base[section]["topology_bank"]:
            source = Path(name)
            relative = source.relative_to(parent)
            if digest(source) != recorded["inputs"][str(relative)]:
                raise ValueError(f"Parent layout changed: {source}")
            dest = root / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
            paths.append(str(dest))
        base[section]["topology_bank"] = paths
    if base["arch"]["hidden_dim"] != DESIGN["width"] or not base["cage4_enhanced_obs"]:
        raise ValueError("The experiment must use the previous enhanced 512-wide architecture")
    (out / "base-recipe.yaml").write_text(yaml.safe_dump(base, sort_keys=False))
    shutil.copyfile(HERE / "protocol.json", out / "protocol.json")
    for trial in PROTOCOL["trials"]:
        phase, mode, _ = trial["id"].split("-")
        recipe = copy.deepcopy(base)
        recipe["blue_previous_action"] = mode
        updates = DESIGN["smoke_updates" if phase == "smoke" else "production_updates"]
        recipe["train"]["total_timesteps"] = updates * DESIGN["steps_per_update"]
        # A production run is about four GPU hours through its final checkpoint.
        recipe["jax"]["checkpoint_every_updates"] = 0
        (out / f"{trial['id']}.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    write(
        out / "manifest.json",
        {
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "experiment_id": experiment.experiment_id,
            "artifact_location": experiment.artifact_location,
            "parent_manifest_sha256": digest(parent / "inputs/manifest.json"),
            "inputs": {str(p.relative_to(root)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
        },
    )


def checkpoint(root, trial, manifest, *, initial=False):
    evidence = root / "evidence" / trial
    records = load_records(evidence)
    owner = only(
        row
        for row in records
        if row["kind"] == "attempt"
        and row["execution_kind"] == "training"
        and row["trial_id"] == trial
        and row["status"] == "succeeded"
    )
    steps = DESIGN["steps_per_update"] * DESIGN["smoke_updates" if trial.startswith("smoke") else "production_updates"]
    key = "initial_checkpoint" if initial else f"checkpoint_{steps}"
    selected = owner["facts"][key]["value"]
    if selected["environment_steps"] != (0 if initial else steps):
        raise ValueError("Selected checkpoint did not meet its budget")
    if owner["facts"]["source_revision"]["value"] != manifest["revision"]:
        raise ValueError("Selected training used another revision")
    indexed = {row["id"]: row for row in records}
    model, sidecar = (indexed[selected[key]] for key in ("model", "sidecar"))
    for artifact in (model, sidecar):
        if artifact["producer_id"] != owner["id"] or digest(evidence / artifact["uri"]) != artifact["sha256"]:
            raise ValueError("Selected checkpoint byte or ownership mismatch")
    return evidence, owner, model, sidecar


def evaluate(root, trial):
    import jax
    from jaxborg.evaluation.scripted_capture import run_scripted

    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:cpus])
    if jax.default_backend() != "cpu":
        raise ValueError("Use CPU evaluation")
    manifest = read(root / "inputs/manifest.json")
    evidence, owner, model, sidecar = checkpoint(root, trial, manifest)
    phase, mode, _ = trial.split("-")
    smoke = phase == "smoke"
    source_recipe = evidence / sidecar["uri"]
    source = yaml.safe_load(source_recipe.read_text())
    if source["blue_previous_action"] != mode:
        raise ValueError("Evaluation must use the trained feedback contract")
    paths = [Path(path) for path in source["eval"]["topology_bank"]]
    seeds = DESIGN["evaluation_seeds"]
    if smoke:
        paths, seeds = paths[:1], seeds[:1]
    for path in paths:
        if digest(path) != manifest["inputs"][str(path.relative_to(root))]:
            raise ValueError("Held-out layout hash differs from the manifest")
    recipe = {
        "algorithm": "ippo",
        "cage4_enhanced_obs": True,
        "blue_previous_action": mode,
        "train": {"variant": "cc4_stock"},
        "eval": {
            "variant": "cc4_stock",
            "policy_backend": "jax",
            "topology_bank": [str(path) for path in paths],
            "topology_sampling": "exhaustive",
            "cia": {"enabled": True, "metric": "resilience", "role_assignment": "fixed_per_topology"},
        },
    }
    output = root / "evaluations" / trial
    output.mkdir()
    config = output / "effective-recipe.yaml"
    config.write_text(yaml.safe_dump(recipe, sort_keys=False))
    for selection in ("sample",) if smoke else ("sample", "argmax"):
        print(f"Evaluating {trial} with {selection}", flush=True)
        capture, rows = run_scripted(
            evidence / model["uri"],
            context={
                "root": evidence,
                "checkpoint": model["id"],
                "training_attempt_id": owner["id"],
                "revision": manifest["revision"],
                "trial_id": trial,
                "source_recipe": source_recipe,
                "effective_recipe": config,
                "entrypoint": HERE / "study.py",
                "source_roots": (HERE,),
            },
            return_capture=True,
            trajectories=True,
            base_variant=GameVariant(
                name="cc4_stock", cage4_enhanced_obs=True, resilience_roles=True, blue_previous_action=mode
            ),
            topology_paths=paths,
            reds=["fsm"],
            seeds=seeds,
            episodes_per_seed=1,
            deterministic=selection == "argmax",
            progress=False,
            eval_name=None,
            recipe=recipe,
        )
        if len(only(rows)["per_episode"]) != len(paths) * len(seeds) or capture.tracking is None:
            raise ValueError("Evaluation must finish the panel and record its tracking run")
        paths_to_score = sorted(
            (capture.directory / "artifacts/trajectories").glob("*.json"), key=lambda p: int(p.stem)
        )
        result = capture.directory / "scripted-fsm.jsonl"
        write(
            output / f"{selection}.json",
            {
                "training_attempt_id": owner["id"],
                "evaluation_attempt_id": capture.attempt_id,
                "checkpoint": model["id"],
                "checkpoint_sha256": model["sha256"],
                "run_id": capture.tracking.run_id,
                "result": str(result.relative_to(root)),
                "result_sha256": digest(result),
                "traces": {str(path.relative_to(root)): digest(path) for path in paths_to_score},
            },
        )


def tracked(client, manifest, attempt):
    run = only(client.search_runs([manifest["experiment_id"]], f"tags.`jaxborg.discovery.attempt_id` = '{attempt}'"))
    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("jaxborg.discovery.delivery") != "current"
        or not run.info.artifact_uri.startswith("mlflow-artifacts:/")
    ):
        raise ValueError("Expected a completed run with verified shared tracking delivery")
    return run.info.run_id


def accept(root):
    import numpy as np
    from diagnostics import trace_counts

    manifest = read(root / "inputs/manifest.json")
    client = MlflowClient()
    initial = []
    verified = {}
    for mode in DESIGN["observation_modes"]:
        trial = f"smoke-{mode}-42"
        evidence, _, model, _ = checkpoint(root, trial, manifest, initial=True)
        initial.append(load_file(str(evidence / model["uri"])))
        evidence, owner, model, _ = checkpoint(root, trial, manifest)
        receipt = read(root / "evaluations" / trial / "sample.json")
        path, expected = only(receipt["traces"].items())
        trace = root / path
        if digest(trace) != expected:
            raise ValueError("The smoke trace changed")
        _ = trace_counts(trace, mode)
        train_run = tracked(client, manifest, owner["id"])
        eval_run = tracked(client, manifest, receipt["evaluation_attempt_id"])
        with tempfile.TemporaryDirectory() as temporary:
            file = client.download_artifacts(train_run, f"evidence/{model['uri']}", temporary)
            if digest(Path(file)) != model["sha256"] or receipt["checkpoint_sha256"] != model["sha256"]:
                raise ValueError("Downloaded smoke model differs from selected policy")
        verified[mode] = {"training_run": train_run, "evaluation_run": eval_run, "checkpoint": model["id"]}
    if initial[0].keys() != initial[1].keys() or not all(
        np.array_equal(initial[0][key], initial[1][key]) for key in initial[0]
    ):
        raise ValueError("Arms did not start with the same policy and critic weights")
    write(root / "smoke-verified.json", verified)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("prepare", "accept", "evaluate", "smoke-eval", "analyze"))
    parser.add_argument("argument")
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.root, Path(args.argument))
    elif args.phase == "accept":
        accept(args.root)
    elif args.phase == "analyze":
        from diagnostics import analyze

        analyze(args.root)
    else:
        evaluate(args.root, args.argument)
