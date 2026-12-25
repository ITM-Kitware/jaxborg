# Does defender memory change the value of map diversity?

## Abstract

Does a defender gain more from practicing on 100 maps than from facing three fixed opponents instead of one? This comparison asks whether the answer changes when the defender remembers earlier observations or learns from a critic with access to the full simulated network.

## Background and motivation

The [feedforward IPPO study](README.md) asks how to spend a fixed training budget. A defender that remembers events within a game may use experience across maps differently. A critic that can see the whole network during training may also change which experiences help the defender learn.

## Methods

Cross the same [four combinations of maps and frozen opponents](REPRODUCE.md#specify-the-four-new-conditions) with the following defender designs. Every defender plays half its games against one feedforward IPPO opponent that learns alongside it. The other half use one or three frozen learned opponents. The learning opponent starts fresh and can adapt differently to each defender.

| Defender | Memory within a game | Critic during training | Source |
| --- | --- | --- | --- |
| IPPO | None | Local observations | Historical reference |
| MAPPO | None | Global state | New training |
| IPPO with LSTM | Recurrent | Local observations | New training |
| MAPPO with LSTM | Recurrent | Global state | New training |

All actors use local observations. Each learner updates from 96 games per update. Blue plays 48 shared games and 48 against frozen opponents. Red also plays 48 supplemental games. Use the same optimizer settings and unclipped value loss. Recurrent policies replay whole sequences, so the comparison includes changes in network structure and sequence handling.

Use three paired training seeds and score every defender at 20,064,000 steps. Compare 100 maps and one frozen Red with one map and three frozen Reds. A positive reward difference favors map breadth. The primary test uses map 0, familiar to every defender, against held-out Reds. Score ten new maps separately. The [reproduction guide](REPRODUCE_ARCHITECTURES.md) fixes the checkpoints, case assignments and analysis.

## Results

The protocol calls for 36 new defenders and 12 feedforward IPPO reference defenders. No architecture results are reported here. Require all 96 mixed-condition matchups per architecture. Show each training seed and both Red groups before averaging them equally. Report both gains over the one-map, one-opponent reference, their interaction, blocked access, impacts and protected role scores.

## Conclusions

A consistent advantage on map 0 would support transfer to unfamiliar opponents on familiar terrain. A gain confined to the new maps would support a narrower claim about map coverage. A reversal across architectures, Red groups or seeds would limit either conclusion. Historical IPPO comparisons also span training revisions. Higher reward alone cannot establish better protection.
