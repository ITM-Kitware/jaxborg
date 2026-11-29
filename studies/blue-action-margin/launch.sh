#!/bin/bash -l
set -euo pipefail
umask 0002

stage="$1"
revision="$2"
source="${JAXBORG_RUNTIME:?Set the pinned action-selection runtime checkout}"
prefix="$PWD/studies/blue-action-margin"
study="${JAXBORG_EXP_DIR:?Set the study evidence root}"
export JAXBORG_EXP_DIR="$study"
export TMPDIR="$study/runs/$SLURM_JOB_ID/tmp"
: "${MLFLOW_TRACKING_URI:?Set the dedicated JAXborg tracking endpoint}"
export MLFLOW_EXPERIMENT_NAME=jaxborg/blue-action-margin
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONPATH="$source/src"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
cd "$source"
test -z "$(git status --porcelain --untracked-files=all)"
test "$(git rev-parse HEAD)" = "$revision"
curl -fsS "$MLFLOW_TRACKING_URI/health"
.venv/bin/python - "$SLURM_JOB_ID" "$stage" "$revision" "$study" "$prefix" <<'PY'
import os
import re
import subprocess
import sys

job_id, stage, revision, root, prefix = sys.argv[1:]
allocation = subprocess.check_output(["scontrol", "show", "job", job_id, "-d"], text=True)
matches = re.findall(r"CPU_IDs=([0-9,-]+)", allocation)
if len(matches) != 1:
    raise SystemExit("Expected exactly one CPU allocation")
cpus = set()
for part in matches[0].split(","):
    bounds = part.split("-")
    cpus.update(range(int(bounds[0]), int(bounds[-1]) + 1))
if not cpus or len(cpus) > 10:
    raise SystemExit(f"CPU allocation exceeds this study's limit: {sorted(cpus)}")
os.sched_setaffinity(0, cpus)
print(f"ITM CPU affinity: {sorted(os.sched_getaffinity(0))}", flush=True)
subprocess.run(
    [sys.executable, f"{prefix}/run.py", "--root", root, "--stage", stage, "--revision", revision],
    check=True,
)
os.execv(sys.executable, [sys.executable, f"{prefix}/analyze.py", root, "--stage", stage])
PY
