# Run and rebuild

Use the pinned native CybORG and H-MARL runtime from the published baseline. Submit a two-episode serial CPU preflight with `native.py collect` before the formal stages and verify that its uploaded artifact can be downloaded. The formal allocations run `stage.sh collect` on six CPUs, `stage.sh fit` on one GPU, and `stage.sh evaluate` on four CPUs. Use the evaluation attempt name in the declared protocol so the analyzer checks the correct evidence.

Pass each stage through `run_itm.sh EVIDENCE REVISION STAGE bash /absolute/study/stage.sh STAGE`, with Slurm's working directory set to the pinned study checkout. Each phase has its own MLflow attempt and terminal artifact directory.

Rebuild the paired return from the retained evaluation and checkpoint files.

```sh
python studies/expert-blue-distillation/analyze.py "$EVIDENCE_ROOT"
```
