#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Specify shared study evidence root}
revision=${2:?Specify pinned source revision}
phase=${3:?Specify smoke, train, evaluate, or analyze}
checkout=$(git rev-parse --show-toplevel)
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(readlink -f "$root")" = "$root"
python="${JAXBORG_STUDY_PYTHON:-$checkout/.venv/bin/python}"
study="$checkout/studies/blue-hierarchy-from-scratch"
export PYTHONPATH="$checkout/src:$checkout"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAXBORG_EXP_DIR="$root"
export TMPDIR="$root/tmp/$SLURM_JOB_ID"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-hierarchy-from-scratch
export MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
mkdir -p "$TMPDIR"
curl -fsS "$MLFLOW_TRACKING_URI/health"

if [[ "$phase" == smoke ]]; then
  export JAX_PLATFORMS=cpu
  "$python" -u "$study/run.py" train --smoke --condition learned_router --seed 42 --revision "$revision" --output "$root/smoke"
  "$python" - "$root/smoke" "$TMPDIR" <<'PY'
import json
import sys
from pathlib import Path

import mlflow

from jaxborg.evaluation.capture_store import load_records

root, temporary = map(Path, sys.argv[1:])
trial = json.loads((root / "training.json").read_text())
run = mlflow.get_run(trial["run_id"])
if run.info.status != "FINISHED":
    raise ValueError("Expected the finished smoke tracking run")
data = mlflow.artifacts.download_artifacts(run_id=run.info.run_id, artifact_path="evidence", dst_path=str(temporary))
records = load_records(Path(data))
outputs = [row for row in records if row["kind"] == "artifact" and row["role"] == "final Blue checkpoint"]
if len(outputs) != 1 or outputs[0]["sha256"] != trial["checkpoint_sha256"]:
    raise ValueError("The downloaded smoke checkpoint failed verification")
(root / "verified.json").write_text(json.dumps({"run_id": run.info.run_id, "checkpoint_sha256": outputs[0]["sha256"]}) + "\n")
PY
  exit
fi

test -s "$root/smoke/verified.json"
if [[ "$phase" == analyze ]]; then
  export JAX_PLATFORMS=cpu
  "$python" "$study/analyze.py" "$root" > "$root/results.json"
  exit
fi

case "$phase" in
  train) export JAX_PLATFORMS=cuda; test -n "${CUDA_VISIBLE_DEVICES:-}" ;;
  evaluate) export JAX_PLATFORMS=cpu ;;
  *) echo "Unknown study phase: $phase" >&2; exit 2 ;;
esac
arms=(flat alert_router learned_router)
condition="${arms[${SLURM_ARRAY_TASK_ID:?Need the three-condition Slurm array}]}"
for seed in 42 100; do
  "$python" -u "$study/run.py" "$phase" --condition "$condition" --seed "$seed" --revision "$revision" \
    --output "$root/$phase/$condition-$seed" --model-dir "$root/train/$condition-$seed"
done
