# Does rewarding confidentiality during training help Blue protect it?

## Abstract

Blue scored higher on confidentiality in all eight comparisons when training rewarded it explicitly. Standard game reward improved consistently only against the Red that targets confidentiality (CIA-C).

## Background and motivation

The confidentiality bonus adds a weighted confidentiality score to Blue’s usual training reward. Does Blue learn to protect confidentiality without sacrificing game reward?

## Methods

[Blue-only training](https://github.com/ITM-Kitware/jaxborg/tree/77b180a70b19e226292e181c3590089d83930e09/recipes/blue_only/alignment) compared policies trained with and without the bonus at 69.984M steps. Each pair faced the same 100 cases per Red for each of [three training seeds](results/matched-scripted-reds.csv). Bars show the average across seeds. Stock reward excludes the bonus. Higher is better.

## Results

**CIA-C.** Both scores rose in all four settings. For 100-map IPPO-LSTM, confidentiality rose from −8.63 to −1.38 and reward rose by 170 points.

![CIA-C reward and confidentiality by policy and map count](results/cia_c.png)

**Stock FSM.** Reward fell for single-map IPPO-LSTM and 100-map MAPPO despite better confidentiality.

![Stock FSM reward and confidentiality by policy and map count](results/fsm.png)

## Conclusions

The confidentiality gain carried across both opponents. Whether environment diversity reduced the reward cost depended on the algorithm. [Other recipe differences remain unchecked](REPRODUCE.md).
