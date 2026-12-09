#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Shared evidence root}
runtime=${2:?Patched runtime checkout}
python=${3:?Python executable}
phase=${4:?prepare, smoke, smoke-evaluate, train, evaluate, or summarize}
shift 4

study=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$runtime/src:$runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_COMPILATION_CACHE_DIR="$root/xla"
export JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0
export TMPDIR="$root/tmp/${SLURM_JOB_ID:-prepare}"
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
cd "$runtime"

case "$phase" in
    prepare)
        export JAX_PLATFORMS=cpu
        exec "$python" "$study/pilot.py" prepare "$root" "$@"
        ;;
    smoke|train)
        test -n "${SLURM_JOB_ID:-}" && test -n "${CUDA_VISIBLE_DEVICES:-}"
        export JAX_PLATFORMS=cuda
        if [[ "$phase" == smoke ]]; then
            task=${1:-1}
            "$python" -u "$study/train.py" "$root" "$task" 1 --smoke
            if [[ "$task" == 1 ]]; then
                "$python" -u "$study/train.py" "$root" "$task" 2 --smoke --resume-update 1
                "$python" -u "$study/train.py" "$root" "$task" 2 --smoke-reference
                "$python" - "$root" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
trial = json.loads((root / "inputs/manifest.json").read_text())["trials"][1]["id"]
relative = Path(trial) / "update-0002/complete.json"
resumed = json.loads((root / "smoke" / relative).read_text())
uninterrupted = json.loads((root / "smoke-reference" / relative).read_text())
if resumed["state_sha256"] != uninterrupted["state_sha256"]:
    raise ValueError("Resumed training state differs from uninterrupted training")
print("Verified exact resume through the second full rollout")
PY
            fi
        else
            # Keep the tracking database and artifacts in the shared experiment store.
            source "$HOME/jaxborg-exp/shared/store.env"
            task=${SLURM_ARRAY_TASK_ID:?}
            exec "$python" -u "$study/train.py" "$root" "$task" "${1:?Stop update}" --resume-update "${2:-0}"
        fi
        ;;
    smoke-evaluate)
        export JAX_PLATFORMS=cpu JAXBORG_EVAL_BATCH_SIZE=10
        exec "$python" -u "$study/pilot.py" evaluate "$root" 1 2 --smoke
        ;;
    evaluate)
        export JAX_PLATFORMS=cpu JAXBORG_EVAL_BATCH_SIZE=10
        exec "$python" -u "$study/pilot.py" evaluate "$root" "${SLURM_ARRAY_TASK_ID:?}" "${1:?Checkpoint update}"
        ;;
    summarize)
        export JAX_PLATFORMS=cpu
        exec "$python" -u "$study/pilot.py" summarize "$root" "${1:?Checkpoint update}"
        ;;
    *)
        printf 'Unknown phase: %s\n' "$phase" >&2
        exit 2
        ;;
esac
