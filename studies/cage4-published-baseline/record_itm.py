"""Run and record the released Blue evaluation in a CPU allocation on ITM."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import mlflow
from analyze_native import reconstruct
from run_native import checkpoint_digests

HERE = Path(__file__).resolve().parent


def run_stage(root, runtime, stage, seeds):
    python = runtime / ".venv/bin/python"
    workers = []
    try:
        for seed in seeds:
            name = "native-smoke" if stage == "smoke" else f"native-seed-{seed}"
            with (root / "logs" / f"{name}.log").open("x") as log:
                worker = subprocess.Popen(
                    [
                        str(python),
                        "-u",
                        str(HERE / "run_native.py"),
                        "--hmarl",
                        str(runtime / "hmarl"),
                        "--cyborg",
                        str(runtime / "cyborg"),
                        "--stage",
                        stage,
                        "--stream",
                        str(seed),
                        "--output",
                        str(root / name),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            workers.append((name, worker))
        failed = [name for name, worker in workers if worker.wait()]
        if failed:
            raise RuntimeError(f"Native evaluation failed for {failed}. See {root / 'logs'}")
    finally:
        for _, worker in workers:
            if worker.poll() is None:
                worker.terminate()
                worker.wait()


def log_evidence(root, names, result):
    with tempfile.TemporaryDirectory(prefix="native-evidence-") as directory:
        stage = Path(directory)
        for name in names:
            source = root / name
            if source.is_dir():
                shutil.copytree(source, stage / name)
            else:
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        mlflow.log_artifacts(directory, artifact_path="evidence")
    mlflow.log_metrics(
        {"mean_return": result["mean"], "episode_sd": result["episode_sd"], "episodes": result["episodes"]}
    )


def publish_formal(root, seeds):
    result = reconstruct(root)
    output = root / "native-result.json"
    encoded = json.dumps(result, indent=2) + "\n"
    if output.exists():
        if output.read_text() != encoded:
            raise ValueError("Existing result differs from the rebuilt formal score")
    else:
        with output.open("x") as handle:
            handle.write(encoded)
    names = [f"native-seed-{seed}" for seed in seeds]
    logs = [f"logs/{name}.log" for name in names]
    base = ("protocol.json", "installed-runtime.txt", "execution-revision.txt")
    log_evidence(root, (*base, *names, *logs, "native-result.json", "tracking.json"), result)


def repair_formal(root, seeds, experiment_id, analysis_revision):
    tracking = json.loads((root / "tracking.json").read_text())
    if tracking["experiment_id"] != experiment_id:
        raise ValueError("Existing run belongs to a different experiment")
    formal = mlflow.get_run(tracking["formal"])
    source_revision = (root / "execution-revision.txt").read_text().strip()
    if (
        formal.info.experiment_id != experiment_id
        or formal.data.tags.get("jaxborg.source_revision") != source_revision
        or formal.data.tags.get("jaxborg.evidence_root") != str(root)
        or not formal.info.artifact_uri.startswith("mlflow-artifacts:/")
    ):
        raise ValueError("Existing run does not match the retained evidence")
    with mlflow.start_run(run_id=formal.info.run_id):
        mlflow.set_tag("jaxborg.analysis_revision", analysis_revision)
        publish_formal(root, seeds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--repair-formal", action="store_true")
    args = parser.parse_args()
    root, runtime = args.root.resolve(), args.runtime.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE, text=True)
    if revision != args.revision or dirty:
        raise ValueError("ITM execution requires a clean checkout at the declared revision")
    protocol_path = HERE / "protocol.json"
    contract = json.loads(protocol_path.read_bytes())["native"]
    tracking = "jaxborg/cage4-published-baseline"
    experiment = mlflow.set_experiment(tracking)
    if not experiment.artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("The experiment must use the shared MLflow artifact service")
    seeds = contract["formal"]["seeds"]
    if args.repair_formal:
        repair_formal(root, seeds, experiment.experiment_id, revision)
        return
    tags = {
        "jaxborg.scenario": "stock_cage4",
        "jaxborg.policy": "H-MARL Expert",
        "jaxborg.source_revision": revision,
        "jaxborg.eval_env": "cyborg",
        "jaxborg.evidence_root": str(root),
        "jaxborg.protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
    }
    shutil.copyfile(protocol_path, root / "protocol.json")
    shutil.copyfile(runtime / "installed-runtime.txt", root / "installed-runtime.txt")
    inputs = root / "inputs"
    checkpoint = inputs / "checkpoint"
    source = runtime / "hmarl/h-marl-3policy/saved_policies/sub/iter_49"
    shutil.copytree(source, checkpoint, copy_function=shutil.copyfile)
    checkpoint_md5, _ = checkpoint_digests(checkpoint)
    if checkpoint_md5 != contract["checkpoint_md5_of_sorted_md5s"]:
        raise ValueError("Unexpected retained checkpoint")

    base_files = ("protocol.json", "installed-runtime.txt")
    with mlflow.start_run(run_name="native-expert-smoke", tags=tags) as smoke:
        run_stage(root, runtime, "smoke", [contract["smoke"]["seed"]])
        smoke_id = smoke.info.run_id
        result = json.loads((root / "native-smoke/summary.json").read_text())
        log_evidence(root, (*base_files, "native-smoke", "logs/native-smoke.log", "inputs"), result)
    with tempfile.TemporaryDirectory(prefix="native-download-") as directory:
        path = mlflow.artifacts.download_artifacts(
            run_id=smoke_id, artifact_path="evidence/inputs/checkpoint", dst_path=directory
        )
        downloaded_md5, _ = checkpoint_digests(Path(path))
        if downloaded_md5 != checkpoint_md5:
            raise ValueError("Downloaded MLflow checkpoint failed digest verification")

    with mlflow.start_run(run_name="native-expert-formal", tags={**tags, "jaxborg.checkpoint_run_id": smoke_id}) as run:
        (root / "tracking.json").write_text(
            json.dumps({"experiment_id": experiment.experiment_id, "smoke": smoke_id, "formal": run.info.run_id}) + "\n"
        )
        run_stage(root, runtime, "formal", seeds)
        publish_formal(root, seeds)


if __name__ == "__main__":
    main()
