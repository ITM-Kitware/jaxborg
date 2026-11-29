#!/usr/bin/env bash
set -euo pipefail
umask 0002

evidence=$1
runtime=$2
revision=$3
export JAXBORG_EXP_DIR="$evidence"
export TMPDIR="$evidence/tmp/$SLURM_JOB_ID"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/cage4-published-baseline
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
test "$(readlink -f "$evidence")" = "$evidence"
test "$(readlink -f "$runtime")" = "$runtime"
curl -fsS "$MLFLOW_TRACKING_URI/health"
tracking_python="${JAXBORG_TRACKING_PYTHON:?Set the Python executable with MLflow}"
exec "$tracking_python" "$PWD/studies/cage4-published-baseline/record_itm.py" --root "$evidence" --runtime "$runtime" --revision "$revision"
