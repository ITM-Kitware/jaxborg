#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Shared evidence root}
definition=${2:?Study worktree}
runtime=${3:?Runtime worktree}
python=${4:?Pinned ITM Python}
parent=${5:?Original width study evidence root}
phase=${6:?Execution phase}
study="$definition/studies/blue-lstm-width-extension"
export JAXBORG_EXP_DIR="$root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-lstm-width-extension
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
    exec "$python" "$study/study.py" "$root" "$parent" "$phase" ""
fi

test "$(readlink -f "$root")" = "$root"
trials=(production-256-42 production-512-42 production-256-100 production-512-100 production-256-314 production-512-314)
trial="${trials[${SLURM_ARRAY_TASK_ID:-0}]}"
stage="$root"
if [[ "$phase" == smoke || "$phase" == smoke-eval ]]; then
    stage="$root/smoke"
    export JAXBORG_EXP_DIR="$stage"
fi
manifest="$stage/inputs/manifest.json"
readarray -t pins < <("$python" -c 'import json,sys; m=json.load(open(sys.argv[1])); print(m["definition_revision"]); print(m["runtime_revision"])' "$manifest")
test "$(git -C "$definition" rev-parse HEAD)" = "${pins[0]}"
test "$(git rev-parse HEAD)" = "${pins[1]}"
test -z "$(git -C "$definition" status --porcelain --untracked-files=all)"
test -z "$(git status --porcelain --untracked-files=all)"

case "$phase" in
    smoke|train)
        export JAX_PLATFORMS=cuda
        test -n "${CUDA_VISIBLE_DEVICES:-}"
        updates=()
        if [[ "$phase" == train ]]; then
            test -s "$root/smoke-verified.json"
            updates=(--checkpoint-update 1562 --checkpoint-update 2083)
        fi
        input=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["parents"][sys.argv[2]]["state_path"])' "$manifest" "$trial")
        tag="$phase-$trial"
        exec "$python" -u scripts/train/algorithms/ippo_jax.py \
            --recipe "$stage/inputs/$trial.yaml" --seed "${trial##*-}" --tag "$tag" \
            --evidence-root "$stage/evidence/$trial" --protocol "$stage/inputs/protocol.json" \
            --trial "$trial" --expected-revision "${pins[1]}" \
            --resume-state "$input" --extend-fixed-lr-horizon "${updates[@]}"
        ;;
    smoke-eval|evaluate|accept|analyze)
        export JAX_PLATFORMS=cpu
        exec "$python" -u "$study/study.py" "$stage" "$parent" "$phase" "$trial"
        ;;
    *) exit 2 ;;
esac
