# PBT evidence and reproduction

## Find the saved runs on ITM

Use `/data/shared/jaxborg/` as the archive root. PBT run recipes, checkpoints, and evaluations are under `jaxborg-pbt-split/{ippo_jax,mappo_jax,eval}/`. The no-PBT controls in the audit are under `jaxborg-harml-comparison/`. The [audit CSV](results/mappo-stock-fsm-audit.csv) records source paths relative to the root, evaluation IDs, source SHA-256s, evaluator revisions, checkpoint budgets, and exact case overlap. Rebuild overlap by intersecting tuples of layout fingerprint, episode seed, and role-map ID for each saved pair.

The inspected archive contains three seeds each for IPPO-LSTM 50/50 and MAPPO 50/50 with 1 and 100 training maps. It contains two single-map MAPPO 75/25 folders, for seeds 42 and 100. The source runs for IPPO-LSTM 75/25 remain unverified.

## Rebuild the comparison

1. Resolve the intended seeds and checkpoints from the saved bundle and its recipe. Start with the MAPPO 100-map 100/0 and 50/50 pair, then add the IPPO-LSTM and one-map comparisons using the same selection rules.
2. Use the same evaluator revision, reward definition, and held-out case list for the policies in each panel. Record the saved Red checkpoint hash and training map count for every learned-Red panel. Keep same-training-seed matchups out of the other-seed comparison.
3. Plot mean stock Blue reward near 50M, with seed points and explicit labels for mixture and map count. Put stock FSM and frozen learned Reds in separate plots. Keep any checkpoint learning curves as supporting results. Use the recorded step count when usable checkpoints differ.

The figures summarize seeds 42 and 100. The three-seed audit checks case overlap separately and cannot reproduce the plotted means.

## Checkpoints in the figures

Training steps in millions. Each pair lists the 1-map checkpoint first and the 100-map checkpoint second. The held-out evaluation used the same step count for Blue and Red in each matchup.

| Blue | Co-trained / scripted Red | FSM evaluation (Blue) | Held-out evaluation (Blue and Red) |
| --- | --- | --- | --- |
| IPPO-LSTM | 100/0 | 49.92 / 49.92 | 49.968 / 49.968 |
| IPPO-LSTM | 75/25 | 49.92 / 49.92 | 49.968 / 49.968 |
| IPPO-LSTM | 50/50 | 48 / 49.92 | 50.88 / 49.968 |
| MAPPO | 100/0 | 49.968 / 49.968 | 49.968 / 49.968 |
| MAPPO | 50/50 | 48 / 49.92 | 50.88 / 49.968 |

The figures use the reported two-seed means. Seed markers and error bars were transcribed graphically and are approximate.
