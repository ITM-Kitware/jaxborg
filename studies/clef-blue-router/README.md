# Evaluate CLEF forecasts for defensive routing

## Abstract

Can a frozen CLEF probability head forecast the Blue defender's upcoming recovery mode from its current observations?

## Methods

Use disjoint Blue teacher streams for fitting and evaluation. Compare the frozen model with a decision tree, an event-rate control, and persistence on the same held-out windows. Score calibrated probabilities with Brier loss. This protocol evaluates a forecast before a closed-loop routing trial. See [protocol.json](protocol.json).

## Execution

Supply the teacher collection and verified model bundle as described in [reproduce.md](reproduce.md).
