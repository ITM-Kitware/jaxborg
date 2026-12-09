# Studies

Browse each study's README for its question, methods, and findings. See the [study guide](GUIDE.md) for creating or reproducing a study.

## CAGE 4 study methods

The methods use shared recording and replay interfaces. Supply the checkpoints, cases, and MLflow endpoint for the run under review. For studies with a separate stock CAGE 4 trainer or evaluator, use a clean runtime checkout supporting the recorded interfaces and the specified observation contract. The [recorded study runtime](https://github.com/ITM-Kitware/jaxborg/tree/a178ff284866ae12a84196759a594406dc81bbc3) is a starting point for the runtime patches and separate-checkout launchers.

- [Reproduce the published CAGE 4 defender baseline](cage4-published-baseline/README.md)
- [Compare Blue action selection at low probability margins](blue-action-margin/README.md)
- [Test stock-layout bank transfer on a second panel](topology-bank-followup/README.md)
- [Compare masked distillation of H-MARL Expert Blue](expert-blue-distillation/README.md)
- [Evaluate CLEF forecasts for defensive routing](clef-blue-router/README.md)
- [Measure single-policy Blue training across devices](blue-training-device-scaling/README.md)
- [Compare jointly learned Blue hierarchy and flat PPO](blue-hierarchy-from-scratch/README.md)
- [Compare Blue LSTM widths at matched budgets](blue-lstm-width/README.md)
- [Compare feedforward and recurrent Blue PPO](blue-feedforward-baseline/README.md)
- [Continue the paired Blue LSTM width comparison](blue-lstm-width-extension/README.md)
- [Audit Blue recovery on matched episode traces](blue-recovery-trace/README.md)
- [Test previous-action feedback for Blue recovery](blue-action-feedback/README.md)
- [Compare layout diversity and opponent diversity for Blue defense](layout-opponent-diversity/README.md)
