# Recipe guide

Co-training updates both teams. Blue-only runs use scripted Reds.
Both recipe trees group experiments by objective under `alignment/`.

| Objective | Co-training | Blue only |
| --- | --- | --- |
| Add a C, I, or A reward bonus | `cotraining/alignment/bonus/` | `blue_only/alignment/bonus/` |
| Target C, I, or A with a fixed or adaptive penalty for low return | `cotraining/alignment/constrained/` | `blue_only/alignment/constrained/` |
| Use the default reward as a shared control | `cotraining/alignment/unaligned/` | `blue_only/alignment/unaligned/` |
| Keep the default reward and mix Red opponents | `cotraining/alignment/unaligned/pbt/` | `blue_only/alignment/unaligned/pbt/` |

Co-training bonus recipes keep `alignment_full` in their filenames and recipe
names to match existing models. You can find feedforward IPPO bonus recipes
generated from the unaligned controls in each experiment's `recipes/` directory.

Each saved model or checkpoint has a companion `recipe_*.yaml` with the training
and evaluation settings. Use that file to check the original run. Its
`meta.source_path` records where the recipe lived when training started.
For evaluation overrides, check the YAML saved alongside the evaluation
manifest under `eval/manifests/`.

| Other path | Contents |
| --- | --- |
| `*.yaml` | Baselines, CEC Phase 6 diversity experiments, and the annotated `config_all.yaml` example. |
| `cotraining/` | IPPO and MAPPO baselines, recurrent variants, and best responses against frozen policies. |
| `cotraining/pbt_initial_test/` | Earlier 50/50 and 75/25 mixtures of learning and scripted FSM Reds. |
| `cotraining/separate/` | Separate Blue actor and critic networks with Red update and opponent variants. |
| `cotraining/training_configurations/` | Slower Red updates and reward normalization experiments. |
| `cotraining/training_configurations/adaptive_updates/` | Red updates gated by Blue's return. |
| [`hmarl/`](hmarl/README.md) | Evaluation of pretrained H-MARL Expert and Meta policies. |
| `.ippo-plan-*/` | Temporary baseline lookups for IPPO bonus recipes. |
