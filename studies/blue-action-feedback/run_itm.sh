#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Shared study root}
repo=${2:?ITM study checkout}
python=${3:?ITM Python}
parent=${4:?Width study evidence root}
phase=${5:?Execution phase}
study="$repo/studies/blue-action-feedback"
export JAXBORG_EXP_DIR="$root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-action-feedback
export MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
export PYTHONPATH="$repo/src:$repo"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TMPDIR="$root/tmp/${SLURM_JOB_ID:-preparation}"
mkdir -p "$TMPDIR"
cd "$repo"
curl -fsS -o /dev/null "$MLFLOW_TRACKING_URI/health"

if [[ "$phase" == prepare ]]; then
    export JAX_PLATFORMS=cpu
    exec "$python" -u "$study/study.py" "$root" "$phase" "$parent"
fi

test "$(readlink -f "$root")" = "$root"
revision=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$root/inputs/manifest.json")
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=all)"
smoke=(smoke-zero-42 smoke-last-42)
production=(production-zero-42 production-last-42 production-zero-100 production-last-100)
case "$phase" in
    smoke|smoke-eval) trial=${smoke[${SLURM_ARRAY_TASK_ID:?}]} ;;
    train|evaluate) trial=${production[${SLURM_ARRAY_TASK_ID:?}]} ;;
    test|accept|analyze) trial= ;;
    *) exit 2 ;;
esac
case "$phase" in
    test)
        export JAX_PLATFORMS=cpu
        exec "$python" -m pytest -o addopts='' -p no:cacheprovider -q --basetemp="$TMPDIR/pytest" \
            tests/evaluation/test_blue_previous_action.py \
            tests/test_jax_scripted_red_busy_actions.py tests/test_scripted_capture.py::test_completed_opponent_survives_later_failure
        ;;
    smoke|train)
        export JAX_PLATFORMS=cuda
        test -n "${CUDA_VISIBLE_DEVICES:-}"
        [[ "$phase" == smoke ]] || test -s "$root/smoke-verified.json"
        exec "$python" -u scripts/train/algorithms/ippo_jax.py \
            --recipe "$root/inputs/$trial.yaml" --seed "${trial##*-}" --tag "$trial" \
            --evidence-root "$root/evidence/$trial" --protocol "$root/inputs/protocol.json" \
            --trial "$trial" --expected-revision "$revision"
        ;;
    smoke-eval|evaluate|accept|analyze)
        export JAX_PLATFORMS=cpu
        exec "$python" -u "$study/study.py" "$root" "$phase" "$trial"
        ;;
esac
