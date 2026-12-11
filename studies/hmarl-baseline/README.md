# H-MARL defender baselines

## Abstract

Evaluate the released H-MARL Expert and Meta defenders on the same CAGE 4 cases in JAX. The comparison provides a reference for later co-training studies that use the same evaluation cases.

## Background and motivation

[Singh et al.](https://arxiv.org/abs/2410.17351) released Expert and Meta policies. The JAX evaluator in [#27](https://github.com/ITM-Kitware/jaxborg/pull/27) imports those weights and runs both policies through the same simulator.

## Methods

Use the [Expert recipe](../../recipes/hmarl/hmarl_expert.yaml) and [Meta recipe](../../recipes/hmarl/hmarl_meta.yaml). Both use the released `iter_49` weights from the pinned [checkpoint manifest](../../src/jaxborg/pretrained/hmarl_manifest.json). The recipes specify ten generated layouts, ten evaluation seeds, six episodes per seed and layout, and a horizon of 500 steps. Both policies sample actions against the same scripted test panel.

Set `JAXBORG_STUDY_OUTPUT` to a fresh directory outside the checkout. Run both evaluations from the repository root.

```bash
mkdir -p "$JAXBORG_STUDY_OUTPUT"
uv run python scripts/eval/eval_hmarl.py --recipe hmarl_expert \
  --output "$JAXBORG_STUDY_OUTPUT/hmarl-expert.jsonl"
uv run python scripts/eval/eval_hmarl.py --recipe hmarl_meta \
  --output "$JAXBORG_STUDY_OUTPUT/hmarl-meta.jsonl"
```

See the [recipe documentation](../../recipes/hmarl/README.md) for weight import, topology setup, and backend options.

## Results

An [earlier matched screen](https://github.com/ITM-Kitware/jaxborg/blob/373378571f91034c5e748e3abd331ebb8a6a7ee7/studies/defender-transfer/benchmark.md#completed-result-job-4112) scored Expert at -89.625 and Meta at -107.625 mean stock Blue return on 16 shared scenarios against stock FSM Red. The [saved result record](https://github.com/ITM-Kitware/jaxborg/blob/373378571f91034c5e748e3abd331ebb8a6a7ee7/studies/defender-transfer/checks/matched-system-20261107/record.json) identifies the producing revision and selected evaluations. The screen's [reconstruction instructions](https://github.com/ITM-Kitware/jaxborg/blob/373378571f91034c5e748e3abd331ebb8a6a7ee7/studies/defender-transfer/benchmark.md#evidence-and-interpretation) use the retained ITM evidence.

![Mean stock Blue return against stock FSM on 16 shared scenarios. H-MARL Expert averaged -89.625 and H-MARL Meta averaged -107.625.](results/stock-fsm-reward.png)

*Each dot shows the published mean for one fixed checkpoint across the same 16 scenarios.*

The recipe sweep is pending. When a run is selected, record the evaluator commit and link the exact JSONL outputs used to report mean team return and CIA resilience for each policy and test opponent.

### Plot the matched reward difference

Use one panel per test Red. Pair Expert and Meta episode returns in the JSONL by topology fingerprint, role-map ID, and episode seed. Check that scoring rules, episode length, and action selection match across both evaluations.

Plot one dot per held-out layout. Compute **Expert minus Meta** on each matched episode, then average those differences within the layout. Add a zero reference line and mark the mean across layouts. Positive values favor Expert. Label the number of layouts and matched episodes, and use the same reward scale across opponent panels.

The dots show how the difference between these two fixed checkpoints varies across evaluation layouts. For the earlier stock-FSM screen, use the retained episode records above to plot one paired difference per saved scenario.

## Conclusions

The earlier screen provides a stock-FSM reference for those 16 scenarios. The recipe sweep will show how the two policies compare across the wider test panel.
