#!/usr/bin/env bash
set -euo pipefail
umask 007
root=$1
end=$2
python=$3
if [[ "$end" == summary ]]; then
    export JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
    exec "$python" studies/ippo-diversity-factorial/summarize.py "$root" "$root/summary.csv"
fi
: "${SLURM_ARRAY_TASK_ID:?}" "${SLURM_JOB_ID:?}" "${CUDA_VISIBLE_DEVICES:?}"
source "${JAXBORG_STORE_ENV:-$HOME/jaxborg-exp/shared/store.env}"
source scripts/jax_env.sh
export JAXBORG_MLFLOW_EXPERIMENT=ippo-diversity-factorial
if [[ -f "$root/architecture.json" ]]; then
    export JAXBORG_MLFLOW_EXPERIMENT=diversity-architectures
    device=${SLURM_JOB_GPUS:-$CUDA_VISIBLE_DEVICES}
    recovery=$(nvidia-smi -i "$device" --query-gpu=gpu_recovery_action --format=csv,noheader)
    echo "GPU $device recovery action: $recovery"
    if [[ "$recovery" != None ]]; then
        echo 'Holding this task for a healthy allocation.'
        scontrol requeuehold "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
        exit 1
    fi
fi
export PYTHONPATH="$PWD/src:$PWD" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cuda
export JAXBORG_SKIP_POST_TRAINING_EVAL=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$root/tmp/$SLURM_JOB_ID" JAX_COMPILATION_CACHE_DIR="$root/cache"
mkdir -p "$TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
if [[ "$end" == score ]]; then
    exec "$python" studies/ippo-diversity-factorial/score.py "$root" "$SLURM_ARRAY_TASK_ID"
fi
# Keep kernel selection consistent across fresh and resumed training processes.
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_deterministic_ops=true --xla_gpu_autotune_level=0"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 JAXBORG_SHARED_CHECKPOINTS=1
if [[ "$end" == check ]]; then
    exec "$python" "studies/ippo-diversity-factorial/check_resume.py" "$root" "$SLURM_ARRAY_TASK_ID"
fi
exec "$python" "studies/ippo-diversity-factorial/window.py" "$root" "$end" "$SLURM_ARRAY_TASK_ID"
