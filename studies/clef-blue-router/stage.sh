#!/usr/bin/env bash
set -euo pipefail

study="$PWD/studies/clef-blue-router"
stage="${JAXBORG_STAGE_DIR:?}"
root="${JAXBORG_EXP_DIR:?}"
case "$1" in
  prepare)
    teacher="${JAXBORG_TEACHER_COLLECTION:?Set the recorded distillation collection directory}"
    native="${JAXBORG_NATIVE_RUNTIME:?Set the released Expert runtime checkout}/.venv/bin/python"
    readarray -t upstream < <("$native" -c 'import json,sys;x=json.load(open(sys.argv[1])); print(x["run_id"]); print(x["jaxborg.source_revision"])' "$teacher/run.json")
    test "${upstream[1]}" = "${JAXBORG_TEACHER_REVISION:?Set the recorded teacher collection revision}"
    "$native" "$study/study.py" prepare --source "$teacher" --teacher-run "${upstream[0]}" --output "$stage/panel"
    ;;
  infer)
    flash="${JAXBORG_STUDY_PYTHON:?Set the CLEF inference Python executable}"
    "$flash" "$study/study.py" infer --source "$root/prepare/panel" --output "$stage/flash" \
      --model "${JAXBORG_CLEF_MODEL:?Set the CLEF bundle directory}" \
      --manifest "${JAXBORG_CLEF_MANIFEST:?Set the model file manifest}" \
      --manifest-sha256 "${JAXBORG_CLEF_MANIFEST_SHA256:?Set the full manifest hash}" \
      --model-revision "${JAXBORG_CLEF_REVISION:?Set the model release revision}"
    ;;
  *)
    echo "Unknown stage: $1" >&2
    exit 2
    ;;
esac
