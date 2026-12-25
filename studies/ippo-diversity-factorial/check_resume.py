"""Time two full updates and require a restart to reproduce uninterrupted joint training."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from study import read_plan, sha, validate_learning


def verify(root, index):
    from flax.serialization import msgpack_restore, msgpack_serialize

    plan = read_plan(root)
    task = plan["tasks"][index]
    algo = "mappo" if plan.get("architecture", "").startswith("mappo") else "ippo"
    state_dir = Path(os.environ["JAXBORG_EXP_DIR"]) / f"{algo}_jax"
    prefix = f"{task['tag']}_check_{os.environ['SLURM_JOB_ID']}"
    records = []

    def train(suffix, stop, resume=False):
        tag = f"{prefix}_{suffix}"
        dest = state_dir / tag
        if dest.exists() != resume:
            raise ValueError(dest)
        command = [
            sys.executable,
            "scripts/train/algorithms/ippo_jax.py",
            "--tag",
            tag,
            "--recipe",
            str(root / "recipes" / task["recipe"]),
            "--seed",
            str(task["seed"]),
            "--stop-after-update",
            str(stop),
        ]
        if resume:
            command += ["--resume", "latest"]
        start = time.monotonic()
        subprocess.run(command, check=True)
        elapsed = time.monotonic() - start
        checkpoint = dest / "training_latest.msgpack"
        state = msgpack_restore(checkpoint.read_bytes())
        rows = list(map(json.loads, (dest / "metrics.jsonl").read_text().splitlines()))
        if state["completed_updates"] != stop or [r["env_steps"] for r in rows] != [
            48000 * i for i in range(1, stop + 1)
        ]:
            raise ValueError(dest)
        for r in rows:
            if "architecture" in plan:
                validate_learning(r)
            if (
                r["frozen.shared_games"] != 48
                or r["frozen.supplemental_games"] != 48
                or any(r[f"frozen.opponent_{i}_games"] != 48 / task["pool"] for i in range(task["pool"]))
            ):
                raise ValueError("Unexpected exposure")
        records.append(
            dict(tag=tag, stop=stop, seconds=elapsed, run_id=state["train_run_id"], checkpoint=sha(checkpoint))
        )
        print(records[-1], flush=True)
        return msgpack_serialize(state["state"])

    uninterrupted = train("continuous", 2)
    train("resumed", 1)
    resumed = train("resumed", 2, True)
    if uninterrupted != resumed:
        raise ValueError("Restart did not preserve full training state")
    record = dict(revision=plan["revision"], index=index, task=task, job=os.environ["SLURM_JOB_ID"], runs=records)
    (root / "states" / f"verified-{index}.json").write_text(json.dumps(record, indent=2))
    print("Full training states identical after two updates", flush=True)


if __name__ == "__main__":
    verify(Path(sys.argv[1]), int(sys.argv[2]))
