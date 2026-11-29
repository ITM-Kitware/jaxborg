# Measure single-policy Blue training across devices

## Abstract

How do wall time and device time change when one CAGE 4 Blue PPO rollout batch is spread across devices?

## Methods

Keep the initial policy, global environment batch, rollout, and optimizer configuration fixed across the legacy and sharded arms. Validate a matched update before measuring compile time and blocked warm execution on one, two, and four GPUs. See [protocol.json](protocol.json) and [recipe.yaml](recipe.yaml).

## Execution

Run the `smoke` entry point in [run.py](run.py) on CPU before the GPU trials. Use [run_itm.sh](run_itm.sh) in a Slurm allocation with the shared root, source revision, and device count. Rebuild the timing summary with [analyze.py](analyze.py).
