# Compare masked distillation of H-MARL Expert Blue

## Abstract

Can a supervised student reproduce enough of the released Expert Blue policy to transfer to closed-loop native evaluation?

## Methods

Collect Expert decisions and legal-action masks from disjoint native episode streams. Compare students fitted to the teacher distribution and its sampled actions. Pair evaluation layouts and episode seeds across the released Expert and both student conditions. Report off-policy teacher divergence and held-out native team returns. See [protocol.json](protocol.json).

## Execution

Use the same native environment as the [published baseline](../cage4-published-baseline/README.md). Follow [reproduce.md](reproduce.md) to collect, fit, evaluate, and rebuild.
