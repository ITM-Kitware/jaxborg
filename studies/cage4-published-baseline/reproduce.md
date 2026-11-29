# Rebuild the CAGE 4 baseline

Run commands from the JAXborg study worktree. See [protocol.json](protocol.json) for the evidence selection and pins.

## Matched engine comparison

Supply an attempt directory with the original protocol, case ledger, and paired episode files.
Create a JSON contract with keys *source_revision*, *protocol_sha256*, *cases_sha256*, *checkpoint_sha256*, *variants*, *episodes_per_side_per_variant*, and *transitions*.

    python studies/cage4-published-baseline/analyze_history.py "$ATTEMPT" --contract "$CONTRACT" --selection "$NEW_CSV"

## Native H-MARL Expert

Use separate clean checkouts of the two upstream repositories at the revisions in `protocol.json`. The native runtime uses Python 3.10, the pinned CybORG `Requirements.txt`, CPU Torch 2.2.0, Ray RLlib 2.10.0 and PyArrow 15.0.2. Install the pinned CybORG checkout into that environment as an editable package. The harness checks the loaded CybORG source, the checkpoint digest and the clean upstream revisions.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$NATIVE_PYTHON" studies/cage4-published-baseline/run_native.py \
  --hmarl "$HMARL_SOURCE" --cyborg "$CYBORG_SOURCE" \
  --stage smoke --output "$NEW_SMOKE_DIRECTORY"
for seed in 0 1 2 3 4 5 6 7 8 9; do
  "$NATIVE_PYTHON" studies/cage4-published-baseline/run_native.py \
    --hmarl "$HMARL_SOURCE" --cyborg "$CYBORG_SOURCE" \
    --stage formal --stream "$seed" --output "$EVIDENCE/native-seed-$seed"
done
python3 studies/cage4-published-baseline/analyze_native.py "$EVIDENCE" \
  --output "$NEW_RESULT_JSON"
```

The runner calls the authors' evaluator and captures the same episode vector passed to its standard-deviation calculation. Each completed stream saves the ordered returns, their digest, score summary and execution provenance. The analyzer verifies all 100 returns and computes an interval by bootstrapping entire seeded streams. Run the ten formal CPU streams in parallel.

## Recorded Slurm evaluation

The same protocol has a CPU-only Slurm entrypoint. Its smoke stage checks the released checkpoint and downloads the tracked artifact to verify evidence delivery before running the formal streams.

```sh
sbatch --partition="$CPU_PARTITION" --cpus-per-task=10 --mem=16G --time=01:00:00 \
  --chdir="$CHECKOUT" --output="$EVIDENCE/logs/%j.out" \
  "$CHECKOUT/studies/cage4-published-baseline/run_itm.sh" \
  "$EVIDENCE" "$NATIVE_RUNTIME" "$EXECUTION_REVISION"
```

Create the group-writable evidence and log directories before submitting. The native runtime needs the two clean source checkouts, `.venv`, and `installed-runtime.txt`. The formal selection uses all ten completed streams from one allocation.
