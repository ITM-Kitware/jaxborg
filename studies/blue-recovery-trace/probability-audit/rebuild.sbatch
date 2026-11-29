#!/usr/bin/env bash
set -euo pipefail
umask 0002
root=$1
prior=$2
runtime=$3
python=$4
source=$5
output=$6
export PYTHONPATH="$runtime/src:$runtime"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$root/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
cd "$runtime"
test "$(git rev-parse HEAD)" = "${JAXBORG_RUNTIME_REVISION:?Set the pinned replay runtime revision}"
test -z "$(git status --porcelain)"
exec "$python" -u "$source" "$root" "$prior" "$output"
