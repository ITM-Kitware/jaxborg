#!/usr/bin/env bash
set -euo pipefail
umask 0002

evidence=$1
revision=$2
phase=$3
export JAXBORG_EXP_DIR="$evidence"
export TMPDIR="$evidence/tmp/$SLURM_JOB_ID"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/clef-blue-router
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR"
test "$(readlink -f "$evidence")" = "$evidence"
curl -fsS "$MLFLOW_TRACKING_URI/health"
study="$PWD/studies/clef-blue-router"
recorder="$PWD/studies/expert-blue-distillation/record.py"
tracking="${JAXBORG_TRACKING_PYTHON:?Set the Python executable with MLflow}"
exec "$tracking" "$recorder" --protocol "$study/protocol.json" --root "$evidence/$phase" --revision "$revision" --stage "$phase" -- bash "$study/stage.sh" "$phase"
