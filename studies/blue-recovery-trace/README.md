# Audit Blue recovery on matched episode traces

## Abstract

What does a Blue defender observe after a Remove completes, and which conditions predict repeated actions?

## Methods

Replay a frozen Blue policy on the fixed panel in [protocol.json](protocol.json). Validate replay returns against the retained case ledger and then count Remove outcomes, repeated choices, and changes in observed evidence. A separate probability audit reconstructs policy probabilities from the archived observations and masks.

## Execution

Supply the [width study](../blue-lstm-width/README.md) evidence and a compatible runtime with the full `JAXBORG_RUNTIME_REVISION` set. Run `replay.sbatch ROOT RUNTIME WIDTH_ROOT PYTHON`. Rebuild the counts with `python analyze.py ROOT width --output NEW_REPORT`. To rebuild action probabilities, use [rebuild.sbatch](probability-audit/rebuild.sbatch) with the analysis source and a fresh output path.
