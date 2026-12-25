# Reproduce the H-MARL comparisons

## Rebuild the figures

From the repository root, rebuild the fixed-opponent figure from the [case rewards](results/matched-blue-rewards.csv) and the scripted and learned Red figures from the [co-trained matchup rewards](results/cotraining-matched-rewards.csv) and [stock FSM checkpoint rewards](results/cotraining-stock-fsm.csv).

```bash
uv run --no-project --with matplotlib python studies/hmarl-baseline/plot_rewards.py
uv run --no-project --with matplotlib python studies/hmarl-baseline/plot_cotraining.py
```

## Find the ITM records

On ITM, use the paths below with `itm` group access. Slurm job **6281** produced eight H-MARL evaluation files, one for each Expert or Meta matchup against the four test Reds.

```bash
ssh itm
pilot=/data/shared/jaxborg/paul.elliott/layout-opponent-diversity-20261209/pilot
run="$pilot/hmarl-matched-20m-C7GWa6"
ls "$run"
sacct -X -j 6281 --format=JobID,State,ExitCode
```

| Evidence | Location on ITM |
| --- | --- |
| H-MARL episode records, launcher, and job logs | `$run/*.json`, `$run/evaluate.py`, `$run/evaluate.sh`, `$run/logs/` |
| Test layouts, seeds, and frozen Red identity | `$pilot/expanded-eval-20m-20maps/inputs/manifest.json` |
| Frozen Red checkpoint and training recipe | `$pilot/inputs/held-out/{checkpoint_49920000.safetensors,recipe_checkpoint_49920000.yaml}` |
| JAXborg episode records and model hashes | `$pilot/expanded-eval-20m-20maps/evaluation/update-0416/` for seeds 42 and 100, `$pilot/replication-20m/evaluation/update-0416/` for seeds 314 and 271 |
| Saved 100-map Blue checkpoints and recipes | `$pilot/training/{aggressive-maps-42,cia_i-maps-100}/update-0416/`, `$pilot/replication-20m/training/{aggressive-maps-314,cia_i-maps-271}/update-0416/` |
| Exact runtime | `$pilot/inputs/runtime.bundle` at `f5652533c9f62a1c9de24b1df3895eb32aa32672` |
| Shared H-MARL actors | `/data/shared/paul.elliott/jaxborg-exp/shared/hmarl-native-matched-20261023/inputs/actors.safetensors` |

Each matchup record has 80 cases. Match opponent, layout, episode seed, and role-map ID across defenders. The [pilot README](https://github.com/ITM-Kitware/jaxborg/blob/c4f4cd1ed2b310c249c712c289062b0258c2c12d/studies/layout-opponent-diversity/README.md#testing) describes the held-out panel.

## Replay a matchup on ITM

Use a fresh work directory. The runtime bundle requires [JAXborg commit `45957e2`](https://github.com/ITM-Kitware/jaxborg/commit/45957e2e18fea380bb81d2a62cb2c7ddb5c2034e), which is in the repository history. The recorded evaluator used Python 3.11.13, JAX and jaxlib 0.10.2, Flax 0.12.8, NumPy 2.3.5, and safetensors 0.8.0.

```bash
replay=$(mktemp -d "$HOME/hmarl-replay.XXXXXX")
git clone --no-checkout https://github.com/ITM-Kitware/jaxborg.git "$replay/runtime"
cd "$replay/runtime"
git fetch "$pilot/inputs/runtime.bundle" HEAD
git switch --detach FETCH_HEAD
uv sync --locked --python 3.11.13 --extra cpu

weights=/data/shared/paul.elliott/jaxborg-exp/shared/hmarl-native-matched-20261023/inputs/actors.safetensors
srun --partition=community --cpus-per-task=4 --mem=12G --time=00:50:00 \
  env JAX_PLATFORMS=cpu JAXBORG_EVAL_BATCH_SIZE=10 PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH="$PWD/src:$PWD" .venv/bin/python - \
  "$run/evaluate.py" "$weights" "$replay/expert-fsm.json" <<'PY'
from pathlib import Path
import runpy
import sys

evaluate = runpy.run_path(sys.argv[1])["run"]
evaluate.__globals__["WEIGHTS"] = Path(sys.argv[2])
evaluate("expert", "fsm", Path(sys.argv[3]))
PY
```

Use `expert` or `meta` with `fsm`, `impact`, `cia_a`, or `co-trained` and a fresh output path to replay the other matchups.

## Check the co-trained comparisons

The [matchup CSV](results/cotraining-matched-rewards.csv) indexes the archived evaluations under `/data/shared/jaxborg/jaxborg-harml-comparison/` on ITM. Each row gives the path relative to this root, its SHA-256, the evaluator revision, and the evaluation ID for locating the matchup in the JSONL file. Saved checkpoints and training recipes are under `mappo_jax/` for MAPPO and `ippo_jax/` for IPPO and IPPO-LSTM. For learned matchups, `family` identifies the algorithm used to train the Red, the panel gives its training map count, and `test_red` gives its training seed. Each JSONL stores the checkpoint identities and case rewards.

For each test Red, match layout fingerprints, episode seeds, and role-map IDs across defenders. Each matchup has 600 episodes on 10 layouts. Scripted Reds use all three Blue training seeds (42, 100, and 200). Learned Reds use the two Blue training seeds that differ from the Red's seed, for both Blue training conditions. Average the case rewards within each matchup, then average across Blue checkpoints for each Red, and give each Red equal weight within its pool. Expert and Meta each use one released checkpoint. For the learned Red boxplots, each co-trained Blue point averages the two eligible Red seeds for that Blue training seed. Each Expert or Meta point is a single test Red seed. The scripted H-MARL error bars use the episode standard deviation as recorded by the evaluator. The CSV records the distinct evaluator revisions used by the archived runs.

The stock FSM curves use 180 cases per checkpoint and summarize three training seeds at each step. The dashed references are the separate 600-case fixed H-MARL evaluations in the matchup CSV. The two CSVs record the source path, SHA-256, evaluator revision, and evaluation ID for every point.
