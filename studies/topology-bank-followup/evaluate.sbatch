#!/bin/bash
set -euo pipefail
umask 0002
root=$1
project=$2
revision=$3
mode=$4
python="${JAXBORG_STUDY_PYTHON:?Set the locked CPU evaluator Python executable}"
export JAX_PLATFORMS=cpu JAXBORG_EVAL_BATCH_SIZE=4
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAXBORG_EXP_DIR="$root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/topology-bank-followup
export TMPDIR="$root/tmp/$SLURM_JOB_ID" PYTHONPATH="$project/src"
mkdir -p "$TMPDIR"
cd "$project"
index=${SLURM_ARRAY_TASK_ID:-0}
if [ "$mode" = pilot ]; then
    "$python" -u studies/topology-bank-followup/run.py prepare "$root" "$revision" --archive "${JAXBORG_STUDIES_ROOT:?Set the shared study directory}" \
        --bindings "${JAXBORG_CASE_BINDINGS:?Set the Blue checkpoint binding file}"
fi
if [ "$mode" = analyze ]; then
    exec "$python" -u studies/topology-bank-followup/analyze.py "$root" "$root/results/report.json"
fi
exec "$python" -u studies/topology-bank-followup/run.py "$mode" "$root" "$revision" --index "$index"
