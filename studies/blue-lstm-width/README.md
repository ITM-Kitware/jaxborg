# Compare Blue LSTM widths at matched budgets

## Abstract

How does LSTM width trade off held-out Blue team return against training cost?

## Methods

Train widths 256 and 512 from paired seeds using a shared frozen stock layout bank and the same benchmark opponent. Evaluate both widths on the same reserved layouts and episode roots at each milestone. Report the paired return difference and warm throughput. See [protocol.json](protocol.json) and [recipe.yaml](recipe.yaml).

## Execution

Supply a layout bundle with separate training and evaluation snapshots, plus `inputs/manifest.json` mapping their relative paths to SHA-256 in `input_sha256`. Follow [reproduce.md](reproduce.md) to prepare, train, evaluate, and rebuild.
