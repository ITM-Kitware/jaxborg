# Opponent mix or environment diversity?

## Abstract

Against stock FSM Red, both Blue policies earned higher mean reward with 100 training maps and no population-based training (PBT) than with any tested PBT mix.

## Background and motivation

Does Blue generalize better when it trains on more network layouts or when it sometimes faces a scripted finite-state machine (FSM) instead of its co-trained Red?

## Methods

[MAPPO and IPPO-LSTM](https://github.com/ITM-Kitware/jaxborg/tree/b90e51cc179dacb9cf39bbf33ffdf707ef5ed013/recipes/cotraining/pbt) trained on 1 or 100 maps with co-trained/scripted Red splits of 100/0, 75/25 or 50/50. The plots show means and sample standard deviations across two Blue seeds near 50M steps. The [evaluation](REPRODUCE.md) excluded the unfinished MAPPO 75/25 run.

## Results

**Stock FSM.** Without PBT, moving from 1 to 100 maps raised mean reward by 101 points for IPPO-LSTM and 119 for MAPPO. On 100 maps, 50/50 PBT scored 13 and 49 points lower than co-training alone, respectively.

![Stock FSM reward by training mix and map count](results/fsm.png)

**Held-out learned Reds.** Blue earned less on 100 maps in every mix. Each group faced Reds from a different seed of the same training setup, so stronger Reds could explain the drop.

![Blue reward against learned Reds from other seeds](results/held-out.png)

## Conclusions

The FSM results favor environment diversity alone, but budgets and evaluation cases differed. A separate [MAPPO audit](results/mappo-stock-fsm-audit.csv) found no shared cases. Ranking the mixes requires common cases and fixed Reds.
