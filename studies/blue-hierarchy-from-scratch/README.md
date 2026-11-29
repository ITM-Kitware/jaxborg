# Compare jointly learned Blue hierarchy and flat PPO

## Abstract

Do Blue recovery and investigation skills help when their parameters and the router are trained jointly from scratch?

## Methods

Match the observations, primitive actions, critic, budget, and evaluation cases across flat PPO, a learned router, and a fixed alert router. Report held-out team return and the router's recovery frequency. The [protocol](protocol.json) and [recipe](recipe.yaml) fix the pilot budget and paired seeds.

## Execution

Use the included PPO policy-network hook and [reproduce.md](reproduce.md) to run training, evaluation, and analysis.
