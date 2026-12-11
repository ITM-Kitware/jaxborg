# Layout diversity vs. opponent diversity for Blue defense

## Abstract

**This CAGE 4 pilot gives limited support to the idea that training on more maps helps Blue generalize more than training against more opponents.**

- **Average reward.** At 20M steps, Blue trained on 100 maps with one opponent averaged 18 points more than Blue trained on one map with four opponents. Both were tested on the same unseen maps and against the same unseen opponents.
- **Variation across runs.** Each setup led for two of the four training seeds. Which setup led also varied by learned test opponent.

## Results

At 20M steps, **the 100-map arm scored 18 points higher on average** than the four-opponent arm. Each led in two of the four matched training sets. Both improved on the one-map, one-opponent baseline on average. [Evaluation averages](results/blue-reward-20m.csv)

| What Blue trained on | Mean stock Blue reward |
| --- | ---: |
| 1 map, 1 Red | -1,192.5 |
| 1 map, 4 Reds | -1,153.5 |
| 100 maps, 1 Red | **-1,135.6** |

![Average stock Blue reward by training arm with all four individual seed scores labeled](results/final-blue-reward.png)

Across the four matched seeds, the 100-map arm ranged from 76 points behind to 131 points ahead of the four-opponent arm.

<details>
<summary>Scores by training seed</summary>

| Single Red in the baseline | Blue seed | 1 map, 1 Red | 1 map, 4 Reds | 100 maps, 1 Red |
| --- | ---: | ---: | ---: | ---: |
| Aggressive | 42 | -1,211.9 | **-1,148.8** | -1,175.9 |
| Aggressive | 314 | -1,171.3 | -1,109.6 | **-1,065.8** |
| CIA-I | 100 | -1,200.8 | -1,233.1 | **-1,102.1** |
| CIA-I | 271 | -1,186.2 | **-1,122.3** | -1,198.6 |

</details>

### Against frozen learned Reds

In the exploratory follow-up, the 100-map arm led the four-opponent arm by **57 points** on average across the three one-map test Reds. The four-opponent arm led by **44 points** against the 100-map test Red. [Evaluation averages](results/blue-reward-20m.csv)

![Mean Blue reward by training arm against four frozen learned Reds](results/blue-reward-by-learned-red.png)

## Methods

| Training setup | Training maps | Opponents during training |
| --- | --- | --- |
| Baseline | Map 0 | One scripted opponent |
| More opponents | Map 0 | Aggressive, Stealthy, CIA-C and CIA-I |
| More maps | 100 maps | The same opponent as the baseline |

All opponents follow fixed rules while Blue learns.

### Training

- **Completed.** We trained four IPPO-LSTM runs per arm with independent seeds to 19.968M steps. In each matched set, the three Blues started from the same weights. Aggressive was the single Red for Blue seeds 42 and 314. CIA-I was the single Red for seeds 100 and 271. Only Blue learned. Architecture, observations, reward, optimizer and training budget were the same across setups.
- **One opponent per episode.** In the four-opponent setup, all four Reds got equal exposure and stayed fixed for the episode. The 100-map setup kept the single opponent used in its baseline.
- **Full study plan.** Use eight sets of three runs at 49.968M steps per run, with two Blue seeds for each of the four single Reds.

### Pilot

The first six Blues were tested at 9.984M steps on four held-out maps. We resumed the same runs to 19.968M steps and trained six more Blues with new seeds. We scored all three arms at 19.968M steps on the expanded 20-map test.

### Choosing opponents

- **Use Aggressive, Stealthy, CIA-C and CIA-I.** Aggressive and Stealthy are two documented CAGE 4 play styles. CIA-C and CIA-I add different confidentiality and integrity challenges. Give all four equal time in the training mix. [H-MARL paper, Section 5.2](https://arxiv.org/html/2410.17351#S5.SS2)
- **Compare what changes for Blue.** Test opponents against the same saved defenders, maps and episode seeds. Compare stock reward, confidentiality, integrity and availability. Keep the cases used to pick the pool separate from the final test. [Response diversity in games](https://arxiv.org/abs/2106.04958)
- **Use one shared 100-map bank.** Replace seed 19 with seed 101 so every map supports the same CIA role assignment rules. Keep map 0 in the bank.
- **Keep stock FSM, Impact and CIA-A outside the training pool.** Use learned Reds from separate runs to check how the trained defenders handle harder opponents.

### Testing

- **20 held-out maps.** Use generated map seeds 47000 through 47020, with seed 47009 excluded before scoring because it could not support the fixed CIA role assignment. Use episode seeds 52000 through 52003 and the same roles for every Blue on each map.
- **Main test.** Each Blue played the same 320 episodes, covering 20 maps, four episode seeds and four test Reds. The Reds were stock FSM, Impact, CIA-A and a frozen 100-map co-trained Red from training seed 200.
- **Learned Red follow-up.** The first two runs per arm played three additional Reds co-trained on one map with seeds 42, 100 and 200. The plot includes those Reds and the 100-map Red, all frozen at 49.92M training steps. Each Blue played 80 episodes per test Red on the same 20 maps.
- **Score.** Higher stock Blue reward is better. Average each Blue's reward equally across test cases, then average the four Blue runs per arm for the main result. The follow-up averages the two original runs per arm separately for each test Red. The wider study also plans to report map 0 separately and use ten episode seeds per map and opponent.

## Background and motivation

The Cross-Environment Cooperation paper compared training across many environments in self-play with training on one task alongside a pool of frozen partners. The earlier JAXborg study compared defenders on map 0 and on unseen maps. [CEC, Sections 3 and 4](https://arxiv.org/html/2504.12714v2#S3) · [Familiar-map study](https://github.com/ITM-Kitware/jaxborg/pull/61)

## Code and execution

1. **Prepare the runtime.** In a separate checkout of the [benchmark runtime](https://github.com/ITM-Kitware/jaxborg/commit/45957e2e18fea380bb81d2a62cb2c7ddb5c2034e), apply and commit [runtime.patch](runtime.patch). The patch lets the existing Blue-only PPO loop use the frozen benchmarks and reuses the [numeric checkpoint format](https://github.com/ITM-Kitware/jaxborg/blob/a178ff284866ae12a84196759a594406dc81bbc3/src/jaxborg/evaluation/resume_state.py).
2. **Bind the inputs and check resume.** See [protocol.json](protocol.json) and [recipe.yaml](recipe.yaml). Run `bash run_itm.sh ROOT RUNTIME PYTHON prepare STOCK_BANK EXTRA_MAPS HELD_OUT_RED` with the stock map bank, extra snapshot directory and frozen test checkpoint. For validation, submit `bash /path/to/run_itm.sh ROOT RUNTIME PYTHON smoke 1` with one GPU through the Slurm `--wrap` option. After it completes, submit the same command with `smoke-evaluate` in place of `smoke 1` and use CPUs.
3. **Train and evaluate.** Run `bash submit_itm.sh ROOT RUNTIME PYTHON 208 0 1` to submit the six 9.984M-step runs, evaluation and summary. The last argument caps parallel GPU jobs. To continue from 9.984M to 19.968M, run the same command with `416 208 1`. To continue from 19.968M to 24.96M, use `520 416 1`. For the 49.968M checkpoint use `1041 520 1`.
4. **Read the results.** The run root holds the resolved inputs under `inputs/`, training state and metrics under `training/`, per-episode scores under `evaluation/` and the paired summary under `results/`. Use the `summarize` phase of [run_itm.sh](run_itm.sh) to rebuild a summary from saved evaluation scores in a fresh run root.

5. **Rebuild the figures.** From the repository root, run `uv run --no-project --with matplotlib python studies/layout-opponent-diversity/results/plot_rewards.py`. The [CSV](results/blue-reward-20m.csv) contains one mean per Blue policy and test Red for each test panel. The plots and tables use those means.

## Conclusions

Whether the edge for more maps holds with more training seeds, different opponent mixes or opponents that learn during training remains open.
