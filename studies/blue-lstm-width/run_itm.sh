#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Shared evidence root}
definition=${2:?Study definition checkout}
runtime=${3:?Recorded trainer checkout}
python=${4:?ITM Python}
phase=${5:?Execution phase}
study="$definition/studies/blue-lstm-width"
export JAXBORG_EXP_DIR="$root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-lstm-width
export MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR=false
export PYTHONPATH="$runtime/src:$runtime"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TMPDIR="$root/tmp/${SLURM_JOB_ID:-preparation}"
mkdir -p "$TMPDIR"
cd "$runtime"

if [[ "$phase" == prepare ]]; then
    export JAX_PLATFORMS=cpu
    "$python" "$study/prepare.py" "$root" "$runtime" "${6:?Previous study root}"
    exit
fi

test "$(readlink -f "$root")" = "$root"
curl -fsS "$MLFLOW_TRACKING_URI/health"
manifest="$root/inputs/manifest.json"
readarray -t pins < <("$python" -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["definition_revision"]); print(m["runtime_revision"])' "$manifest")
test "$(git -C "$definition" rev-parse HEAD)" = "${pins[0]}"
test "$(git rev-parse HEAD)" = "${pins[1]}"
test -z "$(git -C "$definition" status --porcelain --untracked-files=all)"
test -z "$(git status --porcelain --untracked-files=all)"

production=(production-256-42 production-512-42 production-256-100 production-512-100 production-256-314 production-512-314)
smoke=(smoke-256-42 smoke-512-42)
index=${SLURM_ARRAY_TASK_ID:-0}
case "$phase" in
    smoke|smoke-eval) trial=${smoke[index]} ;;
    production|evaluate) trial=${production[index]} ;;
    analyze|accept) trial= ;;
    *) exit 2 ;;
esac

case "$phase" in
    smoke|production)
        export JAX_PLATFORMS=cuda
        test -n "${CUDA_VISIBLE_DEVICES:-}"
        shared="$root/inputs"
        updates=(--checkpoint-update 208 --checkpoint-update 520)
        if [[ "$phase" == smoke ]]; then
            updates=()
        else
            test -s "$root/smoke-verified.json"
        fi
        mkdir "$root/runs/$trial"
        exec "$python" -u scripts/train/algorithms/ippo_jax.py \
            --recipe "$shared/$trial.yaml" --seed "${trial##*-}" --tag "$trial" \
            --evidence-root "$root/evidence/$trial" --protocol "$shared/protocol.json" --trial "$trial" \
            --expected-revision "${pins[1]}" "${updates[@]}"
        ;;
    smoke-eval|evaluate|analyze|accept)
        export JAX_PLATFORMS=cpu
        exec "$python" -u "$study/evaluate.py" "$root" "$phase" "$trial"
        ;;
esac
