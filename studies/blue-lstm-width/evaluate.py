"""Evaluate exact Blue training milestones and summarize the paired comparison."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import yaml
from mlflow import MlflowClient
from prepare import DESIGN, PROTOCOL, save_recipe, sha256, write_json

from jaxborg.evaluation.capture_store import load_records
from jaxborg.scenarios.cc4.game_variant import GameVariant


def read_json(path):
    return json.loads(path.read_text())


def only(rows):
    rows = list(rows)
    if len(rows) != 1:
        raise ValueError(f"Expected one selected record, found {len(rows)}")
    return rows[0]


def checkpoint(root, records, trial, steps, revision):
    owner = only(
        record
        for record in records
        if record["kind"] == "attempt"
        and record.get("execution_kind") == "training"
        and record["trial_id"] == trial
        and record["status"] == "succeeded"
        and f"checkpoint_{steps}" in record["facts"]
    )
    if owner["facts"]["source_revision"]["value"] != revision:
        raise ValueError("Training used a different runtime revision")
    selected = owner["facts"][f"checkpoint_{steps}"]["value"]
    if selected["environment_steps"] != steps:
        raise ValueError("Checkpoint was recorded at a different milestone")
    indexed = {record["id"]: record for record in records}
    artifacts = [indexed[selected[kind]] for kind in ("model", "sidecar")]
    for artifact in artifacts:
        path = (root / artifact["uri"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Checkpoint path escaped its evidence store")
        if artifact["producer_id"] != owner["id"] or sha256(path) != artifact["sha256"]:
            raise ValueError("Checkpoint failed ownership or hash verification")
    return owner, *artifacts


def evaluate(root, phase, trial, *, design=DESIGN):
    import jax
    from jaxborg.evaluation.scripted_capture import run_scripted

    cores = int(os.environ.get("SLURM_CPUS_PER_TASK", "8"))
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:cores])
    if jax.default_backend() != "cpu":
        raise ValueError("Evaluation requires a CPU allocation")
    manifest = read_json(root / "inputs/manifest.json")
    smoke = phase == "smoke-eval"
    output = root / "evaluations" / trial
    output.mkdir()
    evidence = root / "evidence" / trial
    records = load_records(evidence)
    base = yaml.safe_load((root / "inputs/base-recipe.yaml").read_text())
    paths = [Path(name) for name in base["eval"]["topology_bank"]]
    seeds = design["evaluation_seeds"]
    if smoke:
        paths, seeds = paths[:1], seeds[:1]
    for path in paths:
        if sha256(path) != manifest["inputs"][str(path.relative_to(root))]:
            raise ValueError("Held-out layout does not match the frozen manifest")
    recipe = {
        "algorithm": "ippo",
        "cage4_enhanced_obs": True,
        "train": {"variant": "cc4_stock"},
        "eval": {
            "variant": "cc4_stock",
            "policy_backend": "jax",
            "topology_bank": [str(path) for path in paths],
            "topology_sampling": "exhaustive",
            "cia": {"enabled": True, "metric": "resilience", "role_assignment": "fixed_per_topology"},
        },
    }
    effective = output / "effective-recipe.yaml"
    effective.write_text(yaml.safe_dump(recipe, sort_keys=False))
    updates = design["smoke_updates" if smoke else "production_updates"]
    for update in updates:
        steps = update * design["steps_per_update"]
        owner, model, sidecar = checkpoint(evidence, records, trial, steps, manifest["runtime_revision"])
        print(f"Evaluating {trial} at {steps:,} environment steps", flush=True)
        capture, rows = run_scripted(
            evidence / model["uri"],
            context={
                "root": evidence,
                "checkpoint": model["id"],
                "training_attempt_id": owner["id"],
                "revision": manifest["runtime_revision"],
                "trial_id": trial,
                "source_recipe": evidence / sidecar["uri"],
                "effective_recipe": effective,
            },
            return_capture=True,
            base_variant=GameVariant(name="cc4_stock", cage4_enhanced_obs=True, resilience_roles=True),
            topology_paths=paths,
            reds=["fsm"],
            seeds=seeds,
            episodes_per_seed=1,
            deterministic=False,
            progress=False,
            eval_name=None,
            recipe=recipe,
        )
        row = only(rows)
        if len(row["per_episode"]) != len(paths) * len(seeds) or capture.tracking is None:
            raise ValueError("Incomplete evaluation or missing tracking")
        artifact = capture.directory / "scripted-fsm.jsonl"
        write_json(
            output / f"{steps}.json",
            {
                "trial": trial,
                "steps": steps,
                "source_revision": manifest["runtime_revision"],
                "definition_revision": manifest["definition_revision"],
                "training_attempt_id": owner["id"],
                "checkpoint": model["id"],
                "checkpoint_sha256": model["sha256"],
                "evaluation_attempt_id": capture.attempt_id,
                "evaluation_id": capture.evaluation_id,
                "run_id": capture.tracking.run_id,
                "result_path": str(artifact.relative_to(root)),
                "result_sha256": sha256(artifact),
            },
        )


def tracked_run(client, manifest, attempt_id):
    runs = client.search_runs(
        [manifest["experiment_id"]],
        filter_string=f"tags.`jaxborg.discovery.attempt_id` = '{attempt_id}'",
    )
    run = only(runs)
    if (
        run.info.status != "FINISHED"
        or run.data.tags.get("jaxborg.discovery.delivery") != "current"
        or not run.info.artifact_uri.startswith("mlflow-artifacts:/")
    ):
        raise ValueError(f"Tracking delivery incomplete for {attempt_id}")
    return run.info.run_id


def warm_seconds(evidence, owner, updates):
    update_dir = evidence / "attempts" / owner.rsplit(":", 1)[-1] / "updates"
    previous = read_json(update_dir / f"{updates - 1}.json")["wall_time_s"]
    final = read_json(update_dir / f"{updates}.json")["wall_time_s"]
    return final - previous


def accept(root):
    import tempfile

    manifest = read_json(root / "inputs/manifest.json")
    inputs = root / "inputs"
    base = yaml.safe_load((inputs / "base-recipe.yaml").read_text())
    client = MlflowClient()
    smoke_runs = {}
    for width in DESIGN["widths"]:
        trial = f"smoke-{width}-42"
        evidence = root / "evidence" / trial
        updates = DESIGN["smoke_updates"][-1]
        steps = DESIGN["steps_per_update"] * updates
        receipt = read_json(root / "evaluations" / trial / f"{steps}.json")
        records = load_records(evidence)
        owner, model, _ = checkpoint(evidence, records, trial, steps, manifest["runtime_revision"])
        run_id = tracked_run(client, manifest, owner["id"])
        eval_run_id = tracked_run(client, manifest, receipt["evaluation_attempt_id"])
        with tempfile.TemporaryDirectory() as temporary:
            downloaded = client.download_artifacts(run_id, f"evidence/{model['uri']}", temporary)
            if sha256(Path(downloaded)) != model["sha256"] or receipt["checkpoint_sha256"] != model["sha256"]:
                raise ValueError("Downloaded checkpoint did not match the evaluated model")
        elapsed = warm_seconds(evidence, owner["id"], updates)
        if elapsed <= 0 or not math.isfinite(elapsed):
            raise ValueError("Invalid warm GPU update time")
        smoke_runs[width] = {
            "training_run_id": run_id,
            "evaluation_run_id": eval_run_id,
            "warm_seconds_per_update": elapsed,
            "predicted_hours": elapsed * DESIGN["production_updates"][-1] / 3600,
            "recovery_stride": max(1, round(4 * 3600 / elapsed)),
        }
    for trial in PROTOCOL["trials"]:
        phase, width, _ = trial["id"].split("-")
        if phase == "production":
            recovery_stride = smoke_runs[int(width)]["recovery_stride"]
            save_recipe(inputs, trial["id"], base, int(width), DESIGN["production_updates"][-1], recovery_stride)
    write_json(
        root / "smoke-verified.json",
        {
            "widths": smoke_runs,
            "production_recipe_sha256": {path.name: sha256(path) for path in sorted(inputs.glob("production-*.yaml"))},
        },
    )


def analyze(root):
    selections, cells, absent = [], {}, []
    manifest = read_json(root / "inputs/manifest.json")
    client = MlflowClient()
    expected_panel = None
    for seed in DESIGN["training_seeds"]:
        for width in DESIGN["widths"]:
            trial = f"production-{width}-{seed}"
            evidence = root / "evidence" / trial
            records = load_records(evidence) if (evidence / "store.json").exists() else []
            for update in DESIGN["production_updates"]:
                steps = DESIGN["steps_per_update"] * update
                path = root / "evaluations" / trial / f"{steps}.json"
                if not path.is_file():
                    absent.append({"trial": trial, "steps": steps})
                    continue
                receipt = read_json(path)
                owner, model, _ = checkpoint(evidence, records, trial, steps, manifest["runtime_revision"])
                result = root / receipt["result_path"]
                if not (
                    receipt["training_attempt_id"] == owner["id"]
                    and receipt["checkpoint"] == model["id"]
                    and sha256(result) == receipt["result_sha256"]
                ):
                    raise ValueError("Selected evaluation differs from the frozen checkpoint or result")
                row = json.loads(only(result.read_text().splitlines()))
                panel = list(zip(row["per_episode_topology_fingerprints"], row["per_episode_seeds"], strict=True))
                if expected_panel is None:
                    expected_panel = panel
                if panel != expected_panel or len(panel) != 64 or len(set(panel)) != 64:
                    raise ValueError("Held-out cases differ across selected evaluations")
                cells[width, seed, steps] = statistics.mean(row["per_episode"])
                selections.append(
                    {
                        **receipt,
                        "training_run_id": tracked_run(client, manifest, owner["id"]),
                        "mean_return": cells[width, seed, steps],
                    }
                )
    comparisons = []
    for update in DESIGN["production_updates"]:
        steps = DESIGN["steps_per_update"] * update
        for seed in DESIGN["training_seeds"]:
            narrow, wide = [cells.get((width, seed, steps)) for width in DESIGN["widths"]]
            comparisons.append(
                {
                    "seed": seed,
                    "steps": steps,
                    "width_256": narrow,
                    "width_512": wide,
                    "wide_minus_narrow": wide - narrow if wide is not None and narrow is not None else None,
                }
            )
    print(json.dumps({"selection": selections, "pairs": comparisons, "missing": absent}, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("evaluate", "smoke-eval", "accept", "analyze"))
    parser.add_argument("trial")
    args = parser.parse_args()
    if args.phase == "accept":
        accept(args.root)
    elif args.phase == "analyze":
        analyze(args.root)
    else:
        evaluate(args.root, args.phase, args.trial)
