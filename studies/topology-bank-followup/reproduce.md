# Bind and evaluate the topology-bank comparison

Run the study from a clean checkout with the recorded matchup evaluator. Copy this study directory into that runtime checkout and commit it to retain the execution source.

Prepare a JSON binding keyed by `fresh`, `bank-a`, and `bank-b`. Each item contains `study`, `trial`, `attempt`, and the checkpoint `sha256`. Supply the parent directory of those two recorded study stores as `--archive`. Their input protocols must agree on the earlier evaluation panel and frozen opponent. The study validates the records, checkpoint bytes, and topology fingerprints.

    python run.py prepare ROOT REVISION --archive SOURCE_STUDIES --bindings BINDINGS
    python run.py pilot ROOT REVISION
    python run.py production ROOT REVISION --index CELL
    python analyze.py ROOT NEW_REPORT

Use one production task per declared cell. The Slurm wrapper uses `JAXBORG_CASE_BINDINGS` and `JAXBORG_STUDIES_ROOT` during preparation.
