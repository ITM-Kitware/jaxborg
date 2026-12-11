# Layout diversity vs. opponent diversity for Blue defense

## Abstract

Which helps an IPPO-LSTM defender generalize better in CAGE 4, training on 100 maps or training against four scripted opponents? This report covers 12 Blue policies at 19.968M steps, scored on unseen maps against unseen opponents.

## Results

### Average reward at 20M steps

Each row compares three independently trained Blue policies that started from the same weights. All 12 policies played the same **320 episodes** each, covering 20 held-out maps, four test Reds and four episode seeds. Higher stock Blue reward is better.

| Single Red in the baseline | Blue seed | 1 map, 1 Red | 1 map, 4 Reds | 100 maps, 1 Red |
| --- | ---: | ---: | ---: | ---: |
| Aggressive | 42 | -1,211.9 | **-1,148.8** | -1,175.9 |
| Aggressive | 314 | -1,171.3 | -1,109.6 | **-1,065.8** |
| CIA-I | 100 | -1,200.8 | -1,233.1 | **-1,102.1** |
| CIA-I | 271 | -1,186.2 | **-1,122.3** | -1,198.6 |
| **Average** | | **-1,192.5** | **-1,153.5** | **-1,135.6** |

Both kinds of variety improved on the baseline on average. The **100-map Blue led by 18 points** over the four-opponent Blue across the four sets. Each setup won two sets, and the winner flipped with the training seed for both single Reds. [Evaluation averages](results/blue-reward-20m.csv)

![Mean Blue reward for each training setup and seed on the 20-map test](results/final-blue-reward.png)

### Against frozen learned Reds

The original six Blues also faced three additional co-trained Reds, each trained on one map with a different seed. All four learned Reds came from 49.92M-step checkpoints. Each bar averages 80 episodes on the same 20 test maps. [Evaluation averages](results/blue-reward-20m.csv)

![Blue rewards against four learned Reds for the Aggressive seed 42 and CIA-I seed 100 sets](results/blue-reward-by-learned-red.png)

Across the three additional one-map Reds, 100-map training led four-opponent training by **7 points** in the Aggressive set and **107 points** in the CIA-I set. Against the original 100-map Red, four-opponent training led by **45** and **43 points**, respectively.

## Methods

| Training setup | Training maps | Opponents during training |
| --- | --- | --- |
| Baseline | Map 0 | One scripted opponent |
| More opponents | Map 0 | Aggressive, Stealthy, CIA-C and CIA-I |
| More maps | 100 maps | The same opponent as the baseline |

All opponents follow fixed rules while Blue learns.

### Training

- **Completed.** We trained 12 Blues to 19.968M steps in four sets of three. Aggressive was the single Red for Blue seeds 42 and 314. CIA-I was the single Red for seeds 100 and 271. Only Blue learned. Architecture, observations, reward, optimizer and training budget were the same across setups.
- **One opponent per episode.** In the four-opponent setup, all four Reds got equal exposure and stayed fixed for the episode. The 100-map setup kept the single opponent used in its baseline.
- **Full study plan.** Use eight sets of three runs at 49.968M steps per run, with two Blue seeds for each of the four single Reds.

### Pilot

The first six Blues were tested at 9.984M steps on four held-out maps. We resumed the same runs to 19.968M steps and trained six more Blues with new seeds. All 12 were evaluated at 19.968M steps on the expanded 20-map test.

### Choosing opponents

- **Use Aggressive, Stealthy, CIA-C and CIA-I.** Aggressive and Stealthy are two documented CAGE 4 play styles. CIA-C and CIA-I add different confidentiality and integrity challenges. Give all four equal time in the training mix. [H-MARL paper, Section 5.2](https://arxiv.org/html/2410.17351#S5.SS2)
- **Compare what changes for Blue.** Test opponents against the same saved defenders, maps and episode seeds. Compare stock reward, confidentiality, integrity and availability. Keep the cases used to pick the pool separate from the final test. [Response diversity in games](https://arxiv.org/abs/2106.04958)
- **Use one shared 100-map bank.** Replace seed 19 with seed 101 so every map supports the same CIA role assignment rules. Keep map 0 in the bank.
- **Keep stock FSM, Impact and CIA-A outside the training pool.** Use learned Reds from separate runs to check how the trained defenders handle harder opponents.

### Testing

- **20 held-out maps.** Use generated map seeds 47000 through 47020, with seed 47009 excluded before scoring because it could not support the fixed CIA role assignment. Use episode seeds 52000 through 52003 and the same roles for every Blue on each map.
- **Four test Reds.** Use stock FSM, Impact, CIA-A and a frozen 100-map co-trained Red from training seed 200. The follow-up on the first six Blues added one-map co-trained Reds from training seeds 42, 100 and 200.
- **Score.** Average stock Blue reward equally across maps, episode seeds and test Reds. Compare the three Blue setups within each set. The wider study also plans to report map 0 separately and use ten episode seeds per map and opponent.

## Background and motivation

The Cross-Environment Cooperation paper compared training across many environments in self-play with training on one task alongside a pool of frozen partners. The earlier JAXborg study compared defenders on map 0 and on unseen maps. [CEC, Sections 3 and 4](https://arxiv.org/html/2504.12714v2#S3) · [Familiar-map study](https://github.com/ITM-Kitware/jaxborg/pull/61)

## Code and execution

1. **Prepare the runtime.** In a separate checkout of the [benchmark runtime](https://github.com/ITM-Kitware/jaxborg/commit/45957e2e18fea380bb81d2a62cb2c7ddb5c2034e), apply and commit [runtime.patch](runtime.patch). The patch lets the existing Blue-only PPO loop use the frozen benchmarks and reuses the [numeric checkpoint format](https://github.com/ITM-Kitware/jaxborg/blob/a178ff284866ae12a84196759a594406dc81bbc3/src/jaxborg/evaluation/resume_state.py).
2. **Bind the inputs and check resume.** See [protocol.json](protocol.json) and [recipe.yaml](recipe.yaml). Run `bash run_itm.sh ROOT RUNTIME PYTHON prepare STOCK_BANK EXTRA_MAPS HELD_OUT_RED` with the stock map bank, extra snapshot directory and frozen test checkpoint. For validation, submit `bash /path/to/run_itm.sh ROOT RUNTIME PYTHON smoke 1` with one GPU through the Slurm `--wrap` option. After it completes, submit the same command with `smoke-evaluate` in place of `smoke 1` and use CPUs.
3. **Train and evaluate.** Run `bash submit_itm.sh ROOT RUNTIME PYTHON 208 0 1` to submit the six 9.984M-step runs, evaluation and summary. The last argument caps parallel GPU jobs. To continue from 9.984M to 19.968M, run the same command with `416 208 1`. To continue from 19.968M to 24.96M, use `520 416 1`. For the 49.968M checkpoint use `1041 520 1`.
4. **Read the results.** The run root holds the resolved inputs under `inputs/`, training state and metrics under `training/`, per-episode scores under `evaluation/` and the paired summary under `results/`. Use the `summarize` phase of [run_itm.sh](run_itm.sh) to rebuild a summary from saved evaluation scores in a fresh run root.

5. **Rebuild the figures.** From the repository root, run `uv run --no-project --with matplotlib python studies/layout-opponent-diversity/results/plot_rewards.py`. The [CSV](results/blue-reward-20m.csv) contains one mean per Blue policy and test Red for each test panel. The plots and tables use those means.

## Conclusions

This pilot gives a slight edge to more maps for these 12 policies. How often either setup wins when Blue is trained again remains uncertain with two training seeds per single Red.
