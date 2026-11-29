"""Record a bounded ITM study stage using the shared JAXborg MLflow service."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import mlflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    git = ["git", "-C", str(args.protocol.resolve().parent)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if args.revision != revision or subprocess.check_output([*git, "status", "--porcelain"], text=True):
        raise ValueError("Expected a clean checkout at the declared execution revision")
    if not args.command or args.command[0] != "--":
        parser.error("supply the stage command after --")
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise ValueError("Expected the dedicated ITM JAXborg tracking service")
    experiment = mlflow.set_experiment(os.environ["MLFLOW_EXPERIMENT_NAME"])
    if not experiment.artifact_location.startswith("mlflow-artifacts:/"):
        raise ValueError("Expected a shared-service artifact location")
    root = args.root.resolve()
    root.mkdir()
    protocol = root / "protocol.json"
    shutil.copyfile(args.protocol, protocol)
    tags = {
        "jaxborg.source_revision": revision,
        "jaxborg.stage": args.stage,
        "jaxborg.protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "jaxborg.evidence_path": str(root),
        "jaxborg.slurm_job": os.environ["SLURM_JOB_ID"],
    }
    with mlflow.start_run(run_name=args.stage, tags=tags) as run:
        record = {**tags, "run_id": run.info.run_id}
        (root / "run.json").write_text(json.dumps(record, indent=2) + "\n")
        try:
            subprocess.run(args.command[1:], check=True, env={**os.environ, "JAXBORG_STAGE_DIR": str(root)})
        finally:
            with tempfile.TemporaryDirectory(prefix="jaxborg-study-") as temporary:
                copy = Path(temporary) / args.stage
                shutil.copytree(root, copy)
                mlflow.log_artifacts(str(copy), artifact_path="evidence")


if __name__ == "__main__":
    main()
