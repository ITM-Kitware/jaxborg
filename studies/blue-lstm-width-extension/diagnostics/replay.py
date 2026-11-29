"""Replay exact saved Blue checkpoints on the declared stock FSM cases."""

import hashlib
import json
import os
import sys
from pathlib import Path

from jaxborg.evaluation.scripted_capture import run_frozen_scripted

from jaxborg.evaluation.capture_store import load_records
from jaxborg.scenarios.cc4.game_variant import GameVariant

root, parent, extension = map(Path, sys.argv[1:4])
index = int(sys.argv[4])
runtime_revision = sys.argv[5]
plan = json.loads((root / "source/plan.json").read_text())
protocol = json.loads((root / "source/protocol.json").read_text())
cell = plan["replay_cells"][index]
trial = f"production-{cell['width']}-{cell['seed']}"
source = parent if cell["steps"] == plan["checkpoints"][0] else extension
receipt_path = source / "evaluations" / trial / f"{cell['steps']}.json"
receipt = json.loads(receipt_path.read_text())
store = source / "evidence" / trial
records = {row["id"]: row for row in load_records(store)}
entry = records[receipt["checkpoint"]]
owner = records[receipt["training_attempt_id"]]
checkpoint_fact = owner["facts"][f"checkpoint_{cell['steps']}"]["value"]
assert checkpoint_fact["model"] == entry["id"] and entry["producer_id"] == owner["id"]
model, sidecar = (store / records[checkpoint_fact[label]]["uri"] for label in ("model", "sidecar"))
assert hashlib.sha256(model.read_bytes()).hexdigest() == entry["sha256"] == receipt["checkpoint_sha256"]
result = (source / receipt["result_path"]).read_bytes()
assert hashlib.sha256(result).hexdigest() == receipt["result_sha256"]
row = json.loads(result)
expected = {
    key: score
    for key, seed, score in zip(
        row["per_episode_topology_fingerprints"], row["per_episode_seeds"], row["per_episode"], strict=True
    )
    if seed == plan["seed"]
}
assert len(expected) == plan["heldout_layout_count"]
layout_manifest = json.loads((parent / "inputs/manifest.json").read_text())
topologies = sorted((parent / "inputs/topologies/eval").glob("snapshot-*.npz"))
assert len(topologies) == plan["heldout_layout_count"]
for path in topologies:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == layout_manifest["inputs"][str(path.relative_to(parent))]

os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: int(os.environ["SLURM_CPUS_PER_TASK"])])
capture, rows = run_frozen_scripted(
    model,
    root=root / "evidence" / cell["id"],
    protocol=protocol,
    trial_id=cell["id"],
    expected_revision=runtime_revision,
    source_recipe=sidecar,
    effective_recipe=receipt_path.parent / "effective-recipe.yaml",
    topology_paths=topologies,
    base_variant=GameVariant(name="cc4_stock", cage4_enhanced_obs=True, resilience_roles=True),
    reds=["fsm"],
    seeds=[plan["seed"]],
    episodes_per_seed=1,
    deterministic=False,
    trajectories=True,
)
(scored,) = rows
actual = dict(zip(scored["per_episode_topology_fingerprints"], scored["per_episode"], strict=True))
if actual != expected:
    raise ValueError(f"Replay of {cell['id']} differed from its original evaluation")
assert capture.tracking is not None
measurement = capture.directory / "scripted-fsm.jsonl"
traces = sorted((capture.directory / "artifacts/trajectories").glob("*.json"), key=lambda path: int(path.stem))
assert len(traces) == plan["heldout_layout_count"]
selection = {
    **cell,
    "source_receipt": str(receipt_path),
    "source_model_sha256": entry["sha256"],
    "evaluation_attempt_id": capture.attempt_id,
    "run_id": capture.tracking.run_id,
    "evaluation": str(measurement.relative_to(root)),
    "evaluation_sha256": hashlib.sha256(measurement.read_bytes()).hexdigest(),
    "traces": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in traces},
    "scores_match": True,
}
with (root / "selections" / f"{cell['id']}.json").open("x") as out:
    json.dump(selection, out, indent=2)
    out.write("\n")
