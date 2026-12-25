# Do more maps help IPPO defenders more than more opponents?

## Abstract

We will compare two ways to spend a fixed training budget in a simulated network. Does a defender gain more by practicing on 100 maps or by facing three frozen opponents instead of one? The key test uses a map every defender has seen and opponents held out from training.

## Background and motivation

In the [earlier population study](../population-based-training/README.md), different training groups faced different learned opponents at evaluation. Here we give each group the same tests and keep the share of training games against a learning opponent fixed across the four new conditions.

## Methods

The [architecture comparison](ARCHITECTURES.md) varies defender memory and critic inputs with the same training opponents.

We train feedforward IPPO defenders (Blue) with three paired seeds per condition. In each new run, Blue plays half its games against one opponent (Red) that learns alongside it. The other half use previously trained Reds whose policies stay fixed.

| Blue training maps | One frozen Red | Three frozen Reds | Only the learning Red |
| --- | --- | --- | --- |
| Map 0 | Reference | Widen the opponent pool | Reuse one-map control |
| Maps 0 to 99 | Widen map coverage | Widen both | Reuse 100-map benchmark |

At 20,064,000 Blue steps, we compare mean reward against held-out Reds on map 0 and separately on ten new maps. Higher reward is better. The [reproduction guide](REPRODUCE.md) specifies the pairings, contrasts and checks.

## Results

Results are pending for 12 new defenders and six archived controls. We will report each seed alongside the mean and check whether changes in blocked access for simulated users account for reward differences.

## Conclusions

A gain on map 0 would show that wider map coverage can help against unfamiliar opponents even on familiar terrain. A gain confined to new maps would support a narrower claim about map transfer. The archived benchmark tells us whether a mixture is competitive, but training revisions and time spent with the learning Red can also affect that comparison.
