#!/usr/bin/env bash
set -euo pipefail
umask 0002

root=${1:?Shared evidence root}
runtime=${2:?Patched runtime checkout}
python=${3:?Python executable}
stop=${4:-208}
resume=${5:-0}
slots=${6:-1}
runner="$(cd "$(dirname "$0")" && pwd)/run_itm.sh"
test -s "$root/inputs/manifest.json"
mkdir -p "$root/logs"

gate=()
if [[ -n "${7:-}" ]]; then
    gate=(--dependency="afterok:$7" --kill-on-invalid-dep=yes)
fi
printf -v train_command '%q ' bash "$runner" "$root" "$runtime" "$python" train "$stop" "$resume"
printf -v eval_command '%q ' bash "$runner" "$root" "$runtime" "$python" evaluate "$stop"
printf -v summary_command '%q ' bash "$runner" "$root" "$runtime" "$python" summarize "$stop"

training=$(sbatch --parsable --partition=community --job-name=blue-diversity-train \
    "${gate[@]}" --array="0-5%$slots" --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=06:00:00 \
    --output="$root/logs/train-%A-%a.log" --wrap="$train_command")
training=${training%%;*}
printf 'train\t%s\t%s\n' "$training" "$stop" | tee -a "$root/jobs.tsv"

evaluation=$(sbatch --parsable --partition=community --job-name=blue-diversity-eval \
    --dependency="afterok:$training" --kill-on-invalid-dep=yes --array=0-5%4 \
    --cpus-per-task=4 --mem=12G --time=01:00:00 --output="$root/logs/eval-%A-%a.log" \
    --wrap="$eval_command")
evaluation=${evaluation%%;*}
printf 'evaluate\t%s\t%s\n' "$evaluation" "$stop" | tee -a "$root/jobs.tsv"

summary=$(sbatch --parsable --partition=community --job-name=blue-diversity-summary \
    --dependency="afterok:$evaluation" --kill-on-invalid-dep=yes --cpus-per-task=1 --mem=2G \
    --time=00:05:00 --output="$root/logs/summary-%j.log" --wrap="$summary_command")
printf 'summarize\t%s\t%s\n' "${summary%%;*}" "$stop" | tee -a "$root/jobs.tsv"
