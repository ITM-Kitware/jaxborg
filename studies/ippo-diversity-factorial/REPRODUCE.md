# Reproducing the IPPO diversity comparison

This [study](README.md) is a protocol. The repository provides the trainer, scheduler and analysis. Running the protocol requires a compatible checkpoint archive and map snapshots. No checkpoint files or experimental measurements are distributed with this protocol.

## Specify the four new conditions

Start from the [feedforward IPPO recipe](../../recipes/cotraining/alignment/unaligned/cotraining_ippo_unaligned.yaml). The [controller](study.py) crosses map count (1 or 100, starting at 0) with the number of fixed learned opponents (1 or 3) for each of seeds 42, 100 and 200. Both learning policies start fresh. Keep the 1,458-update schedule, 500-step episodes, sampled actions, default reward and two 256-unit hidden layers. Stop the first stage at update 418 for all 12 runs, or 240,768,000 Blue steps in total.

The [joint trainer](../../scripts/train/algorithms/ippo_jax_joint.py) uses 48 shared games and 48 games against fixed opponents for each Blue update. The learning Red uses the shared games and 48 supplemental games. This gives each learner 96 games from 144 simulated games. No fixed opponent receives an update.

| Blue seed | Single frozen Red seed | Three frozen Red seeds |
| --- | --- | --- |
| 42 | 100 | 42, 100, 200 |
| 100 | 200 | 42, 100, 200 |
| 200 | 42 | 42, 100, 200 |

Use the same assignment at both map counts. In the pool, shuffle 16 games per Red across the 48 slots each update. Across the three seed blocks, both conditions allocate exactly 48 games to each identity per update. This balances exposure on average. Reds can differ in strength across defenders and maps. The single Red is tied to the training seed, so the three paired differences matter.

## Assemble the inputs

Use a clean checkout, a Python environment with project dependencies, and a shared filesystem visible to Slurm workers. Run from the repository root. Set ARCHIVE to a directory with these subtrees, LAYOUTS to the snapshot directory, STUDY_ROOT to a writable evidence directory outside Git and TRIAL to a fresh short alphanumeric name. Set JAXBORG_STORE_ENV to an absolute path to a shell file configuring the shared experiment directory and MLflow store. Export it to Slurm. Use a store restricted to the study group. Training workers set JAXBORG_SHARED_CHECKPOINTS=1 to give that group read access to new weights and restart snapshots across allocations.

| Relative input | Required checkpoints | Use |
| --- | --- | --- |
| `pbt/ippo_jax` | 100-map mixed co-training, 69,984,000 steps | Three frozen training Reds |
| `ippo/ippo_jax` | Pure co-training, 1 and 100 maps, 20,064,000 steps | Six benchmark Blues |
| `ippo/ippo_jax` | Same pure runs, 69,984,000 steps | Six test Reds |

The [selector](select_bank.py) defines the directory tags and requires a resolved recipe beside each model. Each input group uses seeds 42, 100 and 200. Use JAX maps with three operational servers, saved as `jax_ops3_seed_NNNNNNNNNN.snapshot.npz` for seeds 0 and 100 through 109. Check that map 0 matches the training layout and that the other ten fingerprints are absent from training.

```sh
study=studies/ippo-diversity-factorial
root="${STUDY_ROOT:?}/${TRIAL:?}"
export JAXBORG_STORE_ENV="${JAXBORG_STORE_ENV:?}"
mkdir -p "$STUDY_ROOT"
python "$study/select_bank.py" "${ARCHIVE:?}" "$root-bank.json"
python "$study/study.py" prepare "$root" --bank "$root-bank.json" --layouts "${LAYOUTS:?}"
git bundle create "$root/source.bundle" HEAD
```

Keep the revision in `plan.json`, the bundle, `bank.json`, `recipes/` and `layouts/` with the run. Preserve the referenced model and recipe files at their recorded paths. The bank records hashes, source revisions and training run IDs. Each worker checks the plan against the checkout.

## Check restart and timing

Run the [restart comparison](check_resume.py) on the target runtime for both ends of the design. Check that both tasks finish successfully, each writes a `states/verified-*.json` record and the projected duration fits the allocation. These short runs use distinct tags.

```sh
sbatch --partition=community --array=0,3%2 --cpus-per-task=8 --mem=48G \
  --time=00:35:00 --gres=gpu:1 --output="$root/logs/check-%A-%a.log" \
  "$study/window.sh" "$root" check "$(command -v python)"
```

Each task compares the full serialized state after two uninterrupted updates with one update followed by a restart and a second update. It also checks realized opponent counts. The [Slurm entry point](window.sh) requests deterministic GPU operations and disables XLA kernel autotuning during training. Preserve those settings at every restart. Use the same interpreter, dependencies and trainer for production.

## Submit and adjust concurrency

```sh
python "$study/study.py" submit "$root" --gpus 3
cat "$root/jobs/initial.tsv"
squeue --me
```

The controller holds the first array until it has submitted the entire chain. Six arrays of 12 one-GPU tasks stop at updates 70, 140, 210, 280, 350 and 418. Each has a two-hour ceiling. The [worker](window.py) saves both learners and verifies progress, model hashes and exposure before the next array can run. Full training state is in `states/`. The inference checkpoint and its recipe live under the experiment store. Each state receipt identifies the corresponding model, run ID and job.

Every task releases its GPU between windows. Dependencies require success across the preceding array. To change the limit for active and queued arrays, use 1, 2 or 3. A reduction lets running tasks finish.

```sh
python "$study/study.py" scale "$root" --gpus 2
```

If submission is interrupted, inspect the job ledger and Slurm state before recovery. Leave incomplete panels unreported. The initial chain ends after scoring and summary. Further training to 69,984,000 steps would be a separate decision for all 12 policies together.

## Score and interpret

The [scorer](score.py) runs six dependent tasks after training, one per table cell in the study README. It uses sampled actions, fixed roles per layout, and batched JAX evaluation. For each Blue seed, use the other two seeds of each test Red family (trained on one or 100 maps). Excluding equal seeds avoids testing a historical Blue against its own co-training partner. The four new conditions never train against these test checkpoints.

| Panel | Maps | Episode seeds per map | Games per pair |
| --- | --- | --- | ---: |
| Familiar | 0 | 1000 through 1119 | 120 |
| New | 100 through 109 | 1000 through 1009 | 100 |

Keep the panels and Red families separate. The scorer records per-game reward, component penalties, event counts, confidentiality, integrity and availability in `scores/` and MLflow. The final CPU job runs the [summarizer](summarize.py) to produce `summary.csv`. Rebuild into a fresh file with the recorded checkout and trial inputs.

```sh
python "$study/summarize.py" "$root" "$root/rebuilt.csv"
cmp "$root/summary.csv" "$root/rebuilt.csv"
```

Require all 144 matched panels and 15,840 games. Average each matchup over cases, then over the two Reds within a family. Calculate differences within each training seed before averaging seeds equally. The three seeds are the replication units. Show all three values and flag changes in sign. Episodes do not multiply the number of independent training runs.

Write A and B for one-map training with one and three frozen Reds, and C and D for the corresponding 100-map conditions. The primary reward contrast is C minus B on the familiar map, separately for each test family. It compares the gain from adding maps (C minus A) with the gain from widening the pool (B minus A). Report both gains since a positive difference can come from a weaker pool condition. Check the same comparison on new maps and the interaction (D minus B) minus (C minus A). Compare C and D separately with pure 100-map co-training. Treat those historical differences as descriptive because training code and exposure can differ.
