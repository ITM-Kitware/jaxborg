# Compare feedforward and recurrent Blue PPO

## Abstract

When does a recurrent CAGE 4 Blue policy outperform a feedforward policy under matched compute budgets?

## Methods

Compare feedforward PPO with the 256-wide [recurrent control](../blue-lstm-width/README.md). Match the observations, training layout bank, benchmark opponent, budget, and reserved evaluation panel. Report paired returns and throughput at each declared checkpoint. See [protocol.json](protocol.json).

## Execution

Use [run_itm.sh](run_itm.sh) with the study checkout, compatible runtime, Python executable, recurrent study root, and phase. The `prepare` phase binds the control layout inputs. Use [study.py](study.py) for evaluation and the paired report.
