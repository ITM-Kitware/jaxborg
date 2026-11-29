#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Shared study root}
definition=${2:?Study checkout}
runtime=${3:?Trainer checkout}
python=${4:?ITM Python}
control=${5:?LSTM width study root}
phase=${6:?Execution phase}
study="$definition/studies/blue-feedforward-baseline"
export JAXBORG_EXP_DIR="$root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-feedforward-baseline
export MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
export PYTHONPATH="$runtime/src:$runtime:$definition/studies/blue-lstm-width"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TMPDIR="$root/tmp/${SLURM_JOB_ID:-preparation}"
mkdir -p "$TMPDIR"
cd "$runtime"
curl -fsS -o /dev/null "$MLFLOW_TRACKING_URI/health"

if [[ "$phase" == prepare ]]; then
    export JAX_PLATFORMS=cpu
    exec "$python" "$study/study.py" "$root" "$control" "$phase" ""
fi

test "$(readlink -f "$root")" = "$root"
readarray -t pins < <("$python" -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["definition_revision"]); print(m["runtime_revision"])' "$root/inputs/manifest.json")
test "$(git -C "$definition" rev-parse HEAD)" = "${pins[0]}"
test "$(git rev-parse HEAD)" = "${pins[1]}"
test -z "$(git -C "$definition" status --porcelain --untracked-files=all)"
test -z "$(git status --porcelain --untracked-files=all)"
seeds=(42 100 314)
case "$phase" in
    smoke|smoke-eval) trial=smoke-ff-42 ;;
    production|evaluate) trial="production-ff-${seeds[${SLURM_ARRAY_TASK_ID:?}]}" ;;
    accept|analyze) trial= ;;
    *) exit 2 ;;
esac
case "$phase" in
    smoke|production)
        export JAX_PLATFORMS=cuda
        test -n "${CUDA_VISIBLE_DEVICES:-}"
        updates=()
        if [[ "$phase" == production ]]; then
            test -s "$root/smoke-verified.json"
            updates=(--checkpoint-update 208)
        fi
        exec "$python" -u scripts/train/algorithms/ippo_jax.py \
            --recipe "$root/inputs/$trial.yaml" --seed "${trial##*-}" --tag "$trial" \
            --evidence-root "$root/evidence/$trial" --protocol "$root/inputs/protocol.json" --trial "$trial" \
            --expected-revision "${pins[1]}" "${updates[@]}"
        ;;
    smoke-eval|evaluate|accept|analyze)
        export JAX_PLATFORMS=cpu
        exec "$python" -u "$study/study.py" "$root" "$control" "$phase" "$trial"
        ;;
esac
