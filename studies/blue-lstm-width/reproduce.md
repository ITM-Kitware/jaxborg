# Reproduce the width comparison

Supply the recorded Blue training and scripted-evaluation runtime, its Python executable, and the layout input bundle described in the README. Set the tracking and cache environment before submission.

Run `run_itm.sh ROOT DEFINITION RUNTIME PYTHON prepare LAYOUT_SOURCE` from the definition checkout. Run `smoke`, `smoke-eval`, and `accept` with the same first four arguments and the phase in the fifth argument. Use matching Slurm array indices for training and CPU evaluation. Once smoke acceptance is recorded, run the six-task `production` and `evaluate` arrays and finish with `analyze`.
