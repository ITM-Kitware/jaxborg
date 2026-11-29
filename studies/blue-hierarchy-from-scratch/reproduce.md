# Execute and rebuild

The study reuses the JAXborg IPPO update and the training and evaluation capture APIs. The native wait mask and action support are identical in all conditions. Activate the locked JAX runtime used for the device-scaling study and set `PYTHONPATH` to the pinned hierarchy checkout.

Submit `run_itm.sh ROOT REVISION smoke` in a Slurm CPU allocation. It checks both learned skill parameter subsets and the router update, verifies the uploaded smoke checkpoint, and gates production. Submit `train` as a three-task array with one GPU per task, followed by `evaluate` as a three-task CPU array. Each task uses its assigned condition and both seeds, writing to separate evidence stores.

After all declared cells complete, rebuild the matched result from the recorded training identities, final checkpoints, and evaluation rows.

```sh
python studies/blue-hierarchy-from-scratch/analyze.py "$ROOT"
```

The training and evaluation receipts identify the dedicated MLflow runs. The study keeps complete returns for every selected episode and uses the declared final checkpoint.
