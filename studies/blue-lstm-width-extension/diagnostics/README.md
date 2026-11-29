# Replay the 50M and 125M checkpoints

The [plan](plan.json) and [protocol](protocol.json) declare the comparison. Use the same layout and seed for matched runs and require each replay return to match its archived evaluation before comparing policy behavior. Report PPO KL, clip fraction, and team return alongside Blue action and reward-component counts.

In a fresh diagnostics root, create `selections/` and copy this directory's `plan.json`, `protocol.json`, and `replay.py` into `source/`. Submit `replay.sbatch ROOT RUNTIME PYTHON WIDTH_ROOT EXTENSION_ROOT REVISION` as a 12-task CPU array. The exact runtime revision identifies the evaluator on the frozen trajectories. Rebuild the report with `python analyze.py ROOT WIDTH_ROOT EXTENSION_ROOT`.
