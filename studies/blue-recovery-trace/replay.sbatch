#!/usr/bin/env bash
set -euo pipefail
umask 0002
r=$1
runtime=$2
prior=$3
python=$4
export JAXBORG_EXP_DIR="$r"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-recovery-trace
export MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
export PYTHONPATH="$runtime/src:$runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu
export TMPDIR="$r/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$runtime"
test "$(git rev-parse HEAD)" = "${JAXBORG_RUNTIME_REVISION:?Set the pinned replay runtime revision}"
test -z "$(git status --porcelain --untracked-files=all)"
"$python" -u - "$r" "$prior" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml
from mlflow import MlflowClient
from jaxborg.checkpoint import sidecar_path
from jaxborg.evaluation.capture_store import load_records
from jaxborg.evaluation.scripted_capture import run_frozen_scripted
from jaxborg.scenarios.cc4.game_variants import GameVariant

root, prior = map(Path, sys.argv[1:])
trial = "production-512-42"
selection_path = prior / "evaluations" / trial / "49968000.json"
selection = json.loads(selection_path.read_text())
store = prior / "evidence" / trial
records = {record["id"]: record for record in load_records(store)}
model = store / records[selection["checkpoint"]]["uri"]
assert hashlib.sha256(model.read_bytes()).hexdigest() == selection["checkpoint_sha256"]
old_results = (prior / selection["result_path"]).read_bytes()
assert hashlib.sha256(old_results).hexdigest() == selection["result_sha256"]
old = json.loads(old_results)
topologies = sorted((prior / "inputs" / "topologies" / "eval").glob("snapshot-*.npz"))
assert len(topologies) == 4
expected = {}
for seed, fingerprint, score in zip(old["per_episode_seeds"], old["per_episode_topology_fingerprints"], old["per_episode"]):
    if seed == 21000:
        assert fingerprint not in expected
        expected[fingerprint] = score
assert len(expected) == 4
client = MlflowClient()
name = os.environ["MLFLOW_EXPERIMENT_NAME"]
experiment = client.get_experiment_by_name(name)
if experiment is None:
    client.create_experiment(name)
    experiment = client.get_experiment_by_name(name)
assert experiment.artifact_location.startswith("mlflow-artifacts:/")
protocol = {
    "schema_version": 1, "kind": "protocol", "id": "blue-recovery-trace-v1",
    "study_id": "blue-recovery-trace", "revision": "1", "selection_rule": "explicit",
    "required_facts": {"attempt": [], "evaluation": []},
    "metric_definitions": [
        {"name": "blue_return", "unit": "score", "direction": "higher", "aggregation": "arithmetic mean",
         "sampling_unit": "Fixed diagnostic cases from the original width panel.",
         "uncertainty": "Single frozen policy and prespecified four configurations; no population inference."}
    ],
    "trials": [{"id": trial, "condition_id": "width-512", "replicate_id": "training-42", "matched_unit_id": None}],
}
plan = {"selection": selection, "expected_by_topology": expected, "topologies": [str(p) for p in topologies],
        "episode_roots": [21000], "read_only_baseline": str(prior)}
(root / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
recipe = prior / "evaluations" / trial / "effective-recipe.yaml"
capture, rows = run_frozen_scripted(
    model,
    root=root / "evidence",
    protocol=protocol,
    trial_id=trial,
    expected_revision=selection["source_revision"],
    source_recipe=sidecar_path(model),
    effective_recipe=recipe,
    topology_paths=topologies,
    base_variant=GameVariant(name="cc4_stock", cage4_enhanced_obs=True, resilience_roles=True),
    reds=["fsm"],
    seeds=[21000],
    episodes_per_seed=1,
    deterministic=False,
    trajectories=True,
)
row = rows[0]
scores = dict(zip(row["per_episode_topology_fingerprints"], row["per_episode"], strict=True))
summary = {"attempt": str(capture.directory), "run_id": capture.tracking.run_id,
           "expected_and_actual_identical": scores == expected,
           "scores": scores, "expected": expected}
(root / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary))
assert scores == expected, "Trace results differed from the original cases."
PY
