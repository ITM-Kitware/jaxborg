# Architecture and map diversity

Does the reward advantage of more layouts over more fixed opponents change when the defender can remember past observations or has a centralized critic during training?

## Comparison

Use the [original four training conditions](REPRODUCE.md#specify-the-four-new-conditions) for each defender. Use three training seeds per condition. The three new groups use feedforward MAPPO, IPPO with an LSTM, and MAPPO with an LSTM. Retain feedforward IPPO from the original protocol as a historical comparison. Report the source revisions separately.

Keep the same learning Red architecture in every run, a feedforward IPPO policy with a local critic. That policy learns from scratch and can adapt differently to each defender. Use the same frozen opponents and the same 48 shared games, 48 frozen games and 48 additional Red games per update. Each team learns from 96 games. Keep the original optimizer settings, including the unclipped value loss. A centralized critic receives global state during training. The actors use local observations. Recurrent policies replay whole sequences. The architecture comparison includes those differences in how sequences and networks are handled.

## Outcomes

Use the first 418 updates of the 1,458-update schedule for every defender, or 20,064,000 Blue steps. Score all twelve policies per architecture at this step, without choosing checkpoints by score. Use sampled actions and the same assignment of test opponents, episode seeds, protected roles and maps as in the [original evaluation](REPRODUCE.md#score-and-interpret). Require all 96 matchups per architecture across the two panels. Keep map 0 separate from the ten held-out layouts. Exclude the matching Red seed at both Red training map counts.

For each training seed, compare 100 maps with one frozen opponent against one map with three frozen opponents. Positive reward differences favor map breadth. Report both gains relative to one map and one frozen opponent, and the difference in those gains when the other factor changes. Report both Red groups separately and weight them equally for the overall mean. Compare the paired contrasts across architectures. Show all three training seeds, access failures, impacts and protected role scores. Opposing signs across Red groups or training seeds limit the scope of any conclusion. A change in stock reward alone cannot establish better protection.

## Reproduction

Use a clean checkout with the same shared environment as the [original launch](REPRODUCE.md). Use a fresh root for each architecture. Supply the original input bank without the derived layouts section, and the exact 110 snapshots numbered 0 to 109. The controller records hashes of the snapshots, input models, resolved settings and source. Preserve a Git bundle of the recorded revision alongside the trial.

```sh
study=studies/ippo-diversity-factorial
python "$study/study.py" prepare "$ROOT" --architecture "$ARCH" --bank "$BANK" --layouts "$LAYOUTS"
python "$study/study.py" submit "$ROOT" --gpus 1
```

Choose `mappo`, `ippo-lstm` or `mappo-lstm`. Use `--dependency` on submission to put the initial checks after an existing Slurm job. Each trial checks both ends of the design against an uninterrupted two-update reference. Training requires both full-state checks to pass. Successive one-GPU jobs run up to 35 updates each, ending at update 418. After training, four scoring tasks evaluate the four conditions and a CPU job writes the matched contrasts to `summary.csv`. Keep the job ledgers, logs, checkpoint receipts, MLflow run IDs and scores with the trial.

