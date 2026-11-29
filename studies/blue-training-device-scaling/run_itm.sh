#!/usr/bin/env bash
set -euo pipefail
umask 0002

study_root=${1:?Specify a fresh shared ITM study root}
revision=${2:?Specify the pinned full source revision}
device_count=${3:?Specify the allocated device count, 2 or 4}
checkout=$(git rev-parse --show-toplevel)
cd "$checkout"
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain --untracked-files=all)"
test -n "${SLURM_JOB_ID:-}"
test -n "${CUDA_VISIBLE_DEVICES:-}"
case "$device_count" in
  2) arms=(legacy-1 mesh-1 mesh-2) ;;
  4) arms=(legacy-1 mesh-1 mesh-2 mesh-4) ;;
  *) echo "Expected 2 or 4 allocated GPUs" >&2; exit 2 ;;
esac
shared_root=$(realpath "${JAXBORG_STUDIES_ROOT:?Set the shared study directory}")
case "$(realpath "$study_root")/" in
  "$shared_root"/*/) ;;
  *) echo "Study root must be in shared Jaxborg study storage" >&2; exit 2 ;;
esac

python="$checkout/.venv/bin/python"
test -x "$python"
export PYTHONPATH="$checkout/src"
export PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAXBORG_EXP_DIR="$study_root"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-training-device-scaling
export TMPDIR="$study_root/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
if [[ -n "${JAX_COMPILATION_CACHE_DIR:-}" ]]; then
  mkdir -p "$JAX_COMPILATION_CACHE_DIR"
fi
curl --fail --silent --show-error "$MLFLOW_TRACKING_URI/health"
nvidia-smi topo -m

"$python" - "$device_count" <<'PY'
import sys

import jax

devices = jax.local_devices()
if len(devices) != int(sys.argv[1]) or {device.platform for device in devices} != {"gpu"}:
    raise SystemExit(f"Unexpected JAX devices: {devices}")
print("JAX devices:", devices)
PY

for trial in "${arms[@]}"; do
  "$python" -u studies/blue-training-device-scaling/run.py run \
    --trial "$trial" --revision "$revision" --evidence-root "$study_root/evidence"
done
"$python" studies/blue-training-device-scaling/analyze.py "$study_root/evidence" \
  --devices "$device_count" --output "$study_root/timing-summary.json"
