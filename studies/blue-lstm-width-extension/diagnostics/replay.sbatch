#!/usr/bin/env bash
set -euo pipefail
umask 0002
root=${1:?Shared diagnostics output path}
runtime=${2:?Pinned runtime worktree}
python=${3:?ITM Python}
parent=${4:?50M baseline root}
extension=${5:?125M extension root}
revision=${6:?Full runtime revision}
export JAXBORG_EXP_DIR="$root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-lstm-width-extension
export MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
export PYTHONPATH="$runtime/src:$runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
export TMPDIR="$root/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$runtime"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(git rev-parse HEAD)" = "$revision"
curl -fsS -o /dev/null "$MLFLOW_TRACKING_URI/health"
exec "$python" -u "$root/source/replay.py" "$root" "$parent" "$extension" "$SLURM_ARRAY_TASK_ID" "$revision"
