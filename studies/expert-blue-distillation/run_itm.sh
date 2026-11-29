#!/usr/bin/env bash
set -euo pipefail
umask 0002

evidence=$1
revision=$2
phase=$3
shift 3
export JAXBORG_EXP_DIR="$evidence"
export TMPDIR="$evidence/tmp/$SLURM_JOB_ID"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/expert-blue-distillation
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
test "$(readlink -f "$evidence")" = "$evidence"
curl -fsS "$MLFLOW_TRACKING_URI/health"
study="$PWD/studies/expert-blue-distillation"
tracking="${JAXBORG_TRACKING_PYTHON:?Set the Python executable with MLflow}"
exec "$tracking" "$study/record.py" --protocol "$study/protocol.json" --root "$evidence/$phase" --revision "$revision" --stage "$phase" -- "$@"
