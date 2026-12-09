# Layout diversity vs. opponent diversity for Blue defense

## Abstract

Which helps an IPPO-LSTM defender generalize better in CAGE 4, training on 100 maps or training against four scripted opponents? The main score is **stock Blue reward on unseen maps against unseen opponents**.

## Methods

| Training setup | Training maps | Opponents during training |
| --- | --- | --- |
| Baseline | Map 0 | One scripted opponent |
| More opponents | Map 0 | Aggressive, Stealthy, CIA-C and CIA-I |
| More maps | 100 maps | The same opponent as the baseline |

All opponents follow fixed rules while Blue learns.

### Training

- **24 runs.** Assign two Blue training seeds to each opponent, for eight distinct seeds. For each opponent and seed, run all three training setups with the same starting Blue weights. That gives eight sets of three runs.
- **49.968M steps per run.** Train only Blue. Use the same IPPO-LSTM architecture, 450-feature observations, simulator rules, reward, optimizer, rollout size and update count. Compare the final checkpoints.
- **One opponent per episode.** In the four-opponent setup, give each opponent equal training exposure. Keep it for the full episode. Choose maps independently of opponents.

### Pilot

- **Train six Blues to 9.984M steps each.** Run all three setups once with Aggressive as the single opponent and once with CIA-I as the single opponent. Use a different Blue training seed for each set of three, with the same starting Blue weights within each set.
- **Test each 9.984M checkpoint on the same cases.** Pick four unseen maps, four opponents and four episode seeds before training. Use stock FSM, Impact, CIA-A and one frozen co-trained Red. Report stock reward for each opponent, the gain over the one-map baseline and the difference between adding maps and adding opponents. Keep this small test panel separate from the final test.
- **Make each run resumable.** Set the learning-rate schedule for 49.968M steps from the start. At 9.984M, save the model, optimizer, random state, environment state, opponent choices and training progress. Test that continuing from the checkpoint matches an uninterrupted short run.
- **Extend the same six runs together.** Check again at 24.96M, then 49.968M if more training is needed. Agreement at 9.984M is an early signal. Check whether the ordering changes at the later checkpoints.

### Choosing opponents

- **Use Aggressive, Stealthy, CIA-C and CIA-I.** Aggressive and Stealthy are two documented CAGE 4 play styles. CIA-C and CIA-I add different confidentiality and integrity challenges. Give all four equal time in the training mix. [H-MARL paper, Section 5.2](https://arxiv.org/html/2410.17351#S5.SS2)
- **Compare what changes for Blue.** Test opponents against the same saved defenders, maps and episode seeds. Compare stock reward, confidentiality, integrity and availability. Keep the cases used to pick the pool separate from the final test. [Response diversity in games](https://arxiv.org/abs/2106.04958)
- **Use one shared 100-map bank.** Replace seed 19 with seed 101 so every map supports the same CIA role assignment rules. Keep map 0 in the bank.
- **Keep stock FSM, Impact and CIA-A outside the training pool.** Use learned Reds from separate runs to check how the trained defenders handle harder opponents.

### Testing

- **Map 0 and 20 unseen stock maps.** Report map 0 separately. Check that the 20 maps were absent from both the training map bank and the earlier test set.
- **At least four unseen opponents.** Choose the test opponents before training. Record the source revision for each opponent and the checkpoint hash for each learned opponent. Test every defender against the same opponents.
- **The same ten episode seeds** for every map and opponent. Use sampled actions and keep the CIA role assignment fixed for each map.

### Analysis

- **Compare gains over the baseline.** For each set of three runs, give each map and test opponent equal weight. Calculate the reward change from adding maps and from adding opponents, then compare those changes.
- **Show how much the result varies.** Report all eight differences and break them down by the opponent used in the baseline. Keep each set of three runs together when estimating uncertainty. Report confidentiality, integrity and availability scores separately from stock Blue reward.
- **Check completeness.** Use every planned test matchup for the main comparison. Record retries under the same run.

## Background and motivation

The Cross-Environment Cooperation paper compared training across many environments in self-play with training on one task alongside a pool of frozen partners. The earlier JAXborg study compared defenders on map 0 and on unseen maps. [CEC, Sections 3 and 4](https://arxiv.org/html/2504.12714v2#S3) · [Familiar-map study](https://github.com/ITM-Kitware/jaxborg/pull/61)

## Code and execution

1. **Prepare the runtime.** In a separate checkout of the [benchmark runtime](https://github.com/ITM-Kitware/jaxborg/commit/45957e2e18fea380bb81d2a62cb2c7ddb5c2034e), apply and commit [runtime.patch](runtime.patch). The patch lets the existing Blue-only PPO loop use the frozen benchmarks and reuses the [numeric checkpoint format](https://github.com/ITM-Kitware/jaxborg/blob/a178ff284866ae12a84196759a594406dc81bbc3/src/jaxborg/evaluation/resume_state.py).
2. **Bind the inputs and check resume.** See [protocol.json](protocol.json) and [recipe.yaml](recipe.yaml). Run `bash run_itm.sh ROOT RUNTIME PYTHON prepare STOCK_BANK EXTRA_MAPS HELD_OUT_RED` with the stock map bank, extra snapshot directory and frozen test checkpoint. For validation, submit `bash /path/to/run_itm.sh ROOT RUNTIME PYTHON smoke 1` with one GPU through the Slurm `--wrap` option. After it completes, submit the same command with `smoke-evaluate` in place of `smoke 1` and use CPUs.
3. **Train and evaluate.** Run `bash submit_itm.sh ROOT RUNTIME PYTHON 208 0 1` to submit the six 9.984M-step runs, evaluation and summary. The last argument caps parallel GPU jobs. To continue from 9.984M to 24.96M, run the same command with `520 208 1`. For the 49.968M checkpoint use `1041 520 1`.
4. **Read the results.** The run root holds the resolved inputs under `inputs/`, training state and metrics under `training/`, per-episode scores under `evaluation/` and the paired summary under `results/`. Use the `summarize` phase of [run_itm.sh](run_itm.sh) to rebuild a summary from saved evaluation scores in a fresh run root.

## Results

**Pending.** The six-run pilot is the first part of the planned 24-run study.

## Conclusions

If adding maps improves reward more than adding opponents across the eight sets of runs, that supports using more maps for this defender, opponent pool, budget and test set. A later study could add both forms of diversity to see how well they work together.
