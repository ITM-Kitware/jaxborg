# Reproduce the architecture comparison

The [study question](ARCHITECTURES.md) has two separate steps. The training checkout generates and scores policies. The reporting checkout verifies the cases across architectures and computes differences. Running the analysis alone requires the trial records in the last section. Exact training also requires the original models, sidecar recipes and map snapshots. The repository includes their [SHA-256 manifest](architecture-inputs.json). It does not distribute these data or any scores.

## Pin the code and inputs

Start in the reporting checkout. Use a fresh, absolute `STUDY_ROOT` outside Git on storage that all workers can access. Set `TRIAL` to a fresh short alphanumeric prefix, `ARCHIVE` to the [checkpoint archive](REPRODUCE.md#assemble-the-inputs), `LAYOUTS` to the directory containing `jax_ops3_seed_NNNNNNNNNN.snapshot.npz` for every seed from 0 through 109 and `JAXBORG_STORE_ENV` to the absolute path of the shared experiment and MLflow profile. The profile must set `JAXBORG_EXP_DIR` and the tracking URI. Keep the study inputs read-only.

Use a CUDA 12 environment on Slurm with Python 3.11.13 and the [locked dependencies](../../uv.lock). Python 3.11 selects JAX and jaxlib 0.10.2, Flax 0.12.8 and Optax 0.2.8. The workers need the same Python executable and checkout on every node. Record the GPU model, driver, package versions and source bundles alongside the plans.

```bash
set -euo pipefail
study=studies/ippo-diversity-factorial
report="$PWD/$study/compare_architectures.py"
training=1476dc94a253eefe9aa6cfeffc5887c85bcd4744
root=${STUDY_ROOT:?}
prefix=${TRIAL:?}
export JAXBORG_STORE_ENV="${JAXBORG_STORE_ENV:?}"
mkdir -p "$root"
git rev-parse HEAD > "$root/report-revision.txt"
git bundle create "$root/report.bundle" HEAD
git worktree add --detach "$root/runtime" "$training"
cd "$root/runtime"
git bundle create "$root/training.bundle" HEAD
uv sync --frozen --python 3.11.13 --extra cuda
py="$PWD/.venv/bin/python"
uv pip freeze --python "$py" > "$root/packages.txt"
"$py" "$study/select_bank.py" "${ARCHIVE:?}" "$root/models.json"
for arch in mappo ippo-lstm mappo-lstm; do
    trial="$root/$prefix-$arch"
    "$py" "$study/study.py" prepare "$trial" --architecture "$arch" \
        --bank "$root/models.json" --layouts "${LAYOUTS:?}"
    "$py" "$report" verify "$arch" "$trial"
done
```

The [selector](select_bank.py) takes three training Reds, six test Reds and six historical Blues from the archive. Model keys in the manifest give the role, training map count and seed. Each trial uses the same frozen Reds. The historical Blues are retained for provenance and excluded from the three new scoring arrays. Use fresh trial names if the store already has these tags. A new site must regenerate the recipes because they contain absolute paths. Never edit the recorded plan to make a file match.

## Submit one architecture at a time

Run this block only for a new training campaign. Keep the runtime checkout clean and pinned until scoring and summary finish. The following dependencies serialize the three campaigns. A later campaign can proceed if a previous one fails. Within a campaign all required jobs must succeed.

```bash
dependency=()
for arch in mappo ippo-lstm mappo-lstm; do
    trial="$root/$prefix-$arch"
    "$py" "$study/study.py" submit "$trial" --gpus 1 "${dependency[@]}"
    dependency=(--dependency "afterany:$(cat "$trial/jobs/summary.txt")")
done
```

Each trial starts with two [restart checks](check_resume.py) at the extremes of the design. Each check compares the serialized state after two uninterrupted updates with one update, a restart and another update. Training requires both checks to pass. The [worker](window.sh) preserves Slurm device selection and holds a task if the GPU reports a recovery action. Inspect the log and allocation before releasing a held task.

The [controller](study.py) submits twelve arrays of twelve one-GPU tasks. Windows end at updates 35, 70, ..., 385 and 418, each with a two-hour limit. To change the number of simultaneous tasks for one trial, use `"$py" "$study/study.py" scale "$trial" --gpus 2` with a cap of 1, 2 or 3. Keep `jobs/initial.tsv`, `jobs/summary.txt`, logs and restart receipts. Follow the [scoring protocol](REPRODUCE.md#score-and-interpret) for the four mixed conditions. Four GPU tasks score 96 matchups and 10,560 games per architecture. A CPU job writes `summary.csv`. Do not extend to update 1,458 or select an intermediate model by score.

## Rebuild from the trial records

Use the feedforward IPPO reference from the [original protocol](REPRODUCE.md) at revision `7d7709646293cb8725c7280b40358b72926d8512`. Its full summary uses 144 matchups, including six historical control policies. Only its four mixed conditions enter the architecture comparison. Preserve the training revisions as separate records.

For each of the four trials keep `plan.json`, `bank.json`, `recipes/`, `states/{0..11}-418.json`, `scores/*.json` and `summary.csv`. Also keep `architecture.json` for the three new trials. The score files encode panel, Blue maps, pool size, Blue seed, Red maps and Red seed in that order. Each has a matching `evaluation.json` in its MLflow run. Retain the referenced model files, sidecars, restart states, `states/verified-{0,3}.json` and `layouts/` for rerunning training or scoring. The comparison can read a copy of the records without accessing a live tracking server.

Run in the reporting checkout with the project dependencies installed. Set each directory variable to the corresponding trial and `OUTPUT` to a fresh CSV path. This command does no training or scoring.

```bash
JAX_PLATFORMS=cpu python studies/ippo-diversity-factorial/compare_architectures.py compare \
    --ippo "${IPPO:?}" --mappo "${MAPPO:?}" \
    --ippo-lstm "${IPPO_LSTM:?}" --mappo-lstm "${MAPPO_LSTM:?}" \
    --output "${OUTPUT:?}"
```

The [comparison](compare_architectures.py) checks revisions, model identities, sampled actions, map fingerprints, fixed roles and episode seeds. It rebuilds each summary from game records and requires agreement with the saved CSV before writing output. A missing or changed case blocks the comparison.

Read `metric=reward` and `comparison=maps_vs_pool` first. A blank `subtract` gives the contrast for the named Blue architecture. Otherwise each seed column gives the Blue contrast minus the corresponding contrast for the named reference. `red_maps=equal` averages the two Red groups within each seed. Keep the familiar and new panels separate. Read `maps_given_one`, `pool_given_one` and `interaction` beside the main contrast. A positive contrast can arise even if both interventions hurt.
