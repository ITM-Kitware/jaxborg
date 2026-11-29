#!/usr/bin/env bash
set -euo pipefail

phase=$1
study="$PWD/studies/expert-blue-distillation"
stage="${JAXBORG_STAGE_DIR:?}"
root="${JAXBORG_EXP_DIR:?}"
runtime="${JAXBORG_NATIVE_RUNTIME:?Set the released Expert runtime checkout}"
native="$runtime/.venv/bin/python"

read_protocol_array() {
  "$native" -c 'import json, sys; print(*json.load(open(sys.argv[1]))[sys.argv[2]], sep="\n")' "$study/protocol.json" "$1"
}

wait_all() {
  local failed=0
  for pid in "$@"; do
    wait "$pid" || failed=1
  done
  return "$failed"
}

case "$phase" in
  collect)
    mapfile -t seeds < <(read_protocol_array train_seeds; read_protocol_array validation_seeds)
    workers=()
    for seed in "${seeds[@]}"; do
      "$native" -u "$study/native.py" collect --runtime "$runtime" --seed "$seed" --output "$stage/$seed" > "$stage/$seed.log" 2>&1 &
      workers+=("$!")
    done
    wait_all "${workers[@]}"
    ;;
  fit)
    "${JAXBORG_STUDY_PYTHON:?Set the CUDA Python executable}" "$study/fit.py" --data "$root/collect" --output "$stage/model" --device cuda
    ;;
  evaluate)
    mapfile -t seeds < <(read_protocol_array test_seeds)
    mapfile -t arms < <(read_protocol_array conditions)
    for arm in "${arms[@]}"; do
      mkdir "$stage/$arm"
      model=()
      if [[ "$arm" != released ]]; then
        model=(--model "$root/fit/model/$arm.npz")
      fi
      workers=()
      for seed in "${seeds[@]}"; do
        "$native" -u "$study/native.py" evaluate --runtime "$runtime" --seed "$seed" --output "$stage/$arm/$seed" --label "$arm" "${model[@]}" > "$stage/$arm/$seed.log" 2>&1 &
        workers+=("$!")
      done
      wait_all "${workers[@]}"
    done
    "$native" "$study/analyze.py" "$root" > "$stage/result.json"
    ;;
  *)
    echo "Unknown stage: $phase" >&2
    exit 2
    ;;
esac
