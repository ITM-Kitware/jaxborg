# H-MARL in the CAGE 4 CEC study

## Abstract

H-MARL Expert led against the scripted CAGE 4 Reds. Against learned MAPPO Reds, 100-map MAPPO Blue nearly matched Expert on the 1-map Red pool and led it by 484 points per episode on the 100-map pool.

## Background and motivation

[H-MARL](https://arxiv.org/abs/2410.17351) uses indicators of compromise to choose specialist policies for tasks such as investigating or recovering hosts. **Expert** chooses by rules and **Meta** learns that choice. [JAXborg’s H-MARL port](https://github.com/ITM-Kitware/jaxborg/pull/27) lets us use both as Blue references for the cross-environment competition (CEC) paper.

## Methods

- **Co-trained Blue.** IPPO, MAPPO, and IPPO-LSTM trained Blue and Red together on 1 or 100 maps, with three training seeds per setting. We compare their saved Blue checkpoints at 49.968M steps with H-MARL Expert and Meta on the same 600 cases per test Red.
- **Test Reds.** The scripted Reds were stock FSM, Aggressive, Stealthy, Impact, CIA-C, CIA-I, and CIA-A. Learned pools use frozen Reds co-trained with Blue using IPPO, MAPPO, or IPPO-LSTM. Each panel shows one Red algorithm and training map count, with three Red seeds (42, 100, 200). The JAXborg Blues in that panel use the named algorithm and a different training seed from the Red they face.
- **Fixed-opponent pilot.** Four [100-map IPPO-LSTM Blues](https://github.com/ITM-Kitware/jaxborg/blob/c4f4cd1ed2b310c249c712c289062b0258c2c12d/studies/layout-opponent-diversity/README.md#training-runs) trained only Blue for 19.968M steps. Two trained against Aggressive and two against CIA-I. They and both H-MARL policies faced stock FSM, Impact, CIA-A, and a frozen IPPO-LSTM Red co-trained with IPPO-LSTM Blue on 100 maps (seed 200, 49.92M steps). Each test Red had 80 cases.

[ITM run records and replay instructions](REPRODUCE.md)

## Results

### Co-trained Blue against scripted Reds

Against stock FSM, frozen co-trained Blue checkpoints were evaluated at 11 training milestones. The curves show the mean and standard deviation across the three training seeds. The H-MARL lines use its fixed stock FSM evaluation.

![Stock FSM Blue reward over training for IPPO, MAPPO, and IPPO-LSTM. Each panel labels the 1-map and 100-map curves and the fixed H-MARL Expert and Meta reference lines.](results/cotraining-stock-fsm.png)

[Stock FSM checkpoint rewards](results/cotraining-stock-fsm.csv)

Expert led against all seven scripted Reds. Among our co-trained Blue policies, 100-map MAPPO had the highest average over those seven Reds.

![Boxplots for Aggressive, Stealthy, and Impact comparing 1-map and 100-map IPPO, MAPPO, and IPPO-LSTM with H-MARL Expert and Meta. Expert has the highest mean in all three panels.](results/cotraining-scripted-reds.png)

### Co-trained Blue against learned Reds

Expert led both IPPO and IPPO-LSTM against their respective Red pools. Against 1-map MAPPO Reds, the median plotted score for 100-map MAPPO Blue was 67 points higher than Expert’s, while Expert’s mean was about 3 points higher. Against 100-map MAPPO Reds, 100-map MAPPO Blue led Expert by 484 points on mean reward.

![Seed-level boxplots for the IPPO, MAPPO, and IPPO-LSTM Red pools. The first row shows Reds trained on 1 map and the second shows Reds trained on 100 maps.](results/cotraining-learned-reds.png)

[Matchup rewards for every test Red](results/cotraining-matched-rewards.csv) · [ITM archive and aggregation](REPRODUCE.md#check-the-co-trained-comparisons)

### Fixed-opponent pilot by test Red

Expert and Meta both led the pilot Blue on every test Red. The gap was largest against the learned IPPO-LSTM Red.

| Test Red | JAXborg Blue | H-MARL Expert | H-MARL Meta |
| --- | ---: | ---: | ---: |
| Stock FSM | −588.4 | −87.1 | −130.1 |
| Impact | −388.6 | −132.2 | −152.7 |
| CIA-A | −680.5 | −111.1 | −163.3 |
| Learned IPPO-LSTM, 100 maps | −2,884.9 | −1,288.2 | −1,650.2 |

![Blue Reward averaged across all four pilot test Reds. H-MARL Expert −404.7, H-MARL Meta −524.1, and JAXborg Blue −1,135.6.](results/matched-blue-reward.png)

[Case rewards](results/matched-blue-rewards.csv) · [Plot script](plot_rewards.py)

## Conclusions

Expert led against scripted Reds, but 100-map MAPPO Blue outscored Expert against 100-map MAPPO Reds. The choice of test opponent changed which defender led.
