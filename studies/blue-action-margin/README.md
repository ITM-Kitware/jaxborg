# Compare Blue action selection at low probability margins

## Abstract

Does sampling only on low-margin decisions recover performance relative to argmax for a frozen recurrent CAGE 4 Blue policy?

## Methods

Compare stochastic evaluation, argmax, and sampling when the top two legal-action probabilities differ by less than the declared threshold. Use identical checkpoints, layouts, episode roots, and scenario settings. Report paired team returns, coverage of action targets, repeats, and the share of decisions that use sampling. The [design](design.json) and [protocol](protocol.json) define the panel and comparisons.

## Execution

Supply two recorded Blue policies and a compatible runtime. Bind the archive with `python prepare.py ROOT --archive MANIFEST`. From the definition checkout, set `JAXBORG_EXP_DIR` to `ROOT` and `JAXBORG_RUNTIME` to the runtime checkout, then run `launch.sh STAGE REVISION` in a CPU allocation. Rebuild with `python analyze.py ROOT --stage formal`.
