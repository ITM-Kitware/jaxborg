# Continue the paired Blue LSTM width comparison

## Abstract

Does the ranking between paired LSTM widths change once training passes 50 million transitions?

## Methods

Resume from the owned checkpoints of the [width comparison](../blue-lstm-width/README.md). Retain the parent evidence, continue with the declared constant-rate schedule, and use the same frozen CPU evaluation cases at later milestones. Compare returns and warm throughput per seed. The [extension plan](extension-plan.json) fixes the selection.

## Execution

Use the [continuation runtime patch](continuation.patch) with the compatible recorded-evaluation runtime described in the study index. Apply it before training and commit the runtime changes. Use [run_itm.sh](run_itm.sh) with the parent evidence root. The [diagnostic protocol](diagnostics/README.md) describes how to replay selected checkpoints and inspect PPO update size and defensive behavior.
