"""Run a single Slurm task and record its next full-state checkpoint."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from study import FINAL, previous, read_plan, sha, sidecar, validate_learning


def main(root, stop, index):
    if not os.environ.get("CUDA_VISIBLE_DEVICES") or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Require a Slurm GPU allocation")
    plan = read_plan(root)
    task = plan["tasks"][index]
    if "architecture" in plan:
        for i in (0, 3):
            verified = json.loads((root / "states" / f"verified-{i}.json").read_bytes())
            if verified["revision"] != plan["revision"] or verified["task"] != plan["tasks"][i]:
                raise ValueError("Missing matching restart check")
    start = previous(stop, plan["window"])
    if index < 0:
        raise ValueError((stop, index))
    name = task["tag"]
    algo = "mappo" if plan.get("architecture", "").startswith("mappo") else "ippo"
    directory = Path(os.environ["JAXBORG_EXP_DIR"]) / f"{algo}_jax" / name
    recipe = root / "recipes" / task["recipe"]
    states = root / "states"
    prefix = states / f"{index}-{stop}"
    receipt = prefix.with_suffix(".json")
    dest = prefix.with_suffix(".msgpack")
    if receipt.exists() or dest.exists():
        raise FileExistsError(prefix)
    argv = [
        sys.executable,
        "scripts/train/algorithms/ippo_jax.py",
        "--recipe",
        str(recipe),
        "--tag",
        name,
        "--seed",
        str(task["seed"]),
        "--stop-after-update",
        str(stop),
    ]
    if start:
        prior = states / f"{index}-{start}.json"
        data = json.loads(prior.read_text())
        resume = prior.with_suffix(".msgpack")
        if data["state_sha256"] != sha(resume) or data["tag"] != name or data["revision"] != plan["revision"]:
            raise ValueError(prior)
        argv += ["--resume", str(resume)]
    elif directory.exists():
        raise FileExistsError(directory)
    print(argv, flush=True)
    subprocess.run(argv, check=True)
    from flax.serialization import msgpack_restore

    checkpoint = directory / "training_latest.msgpack"
    state = msgpack_restore(checkpoint.read_bytes())
    if state["completed_updates"] != stop or state["seed"] != task["seed"] or state["rollout_steps"] != 48000:
        raise ValueError(checkpoint)
    model = directory / (f"model_{name}.safetensors" if stop == FINAL else f"checkpoint_{stop * 48000}.safetensors")
    if not model.is_file() or not state["train_run_id"]:
        raise ValueError(model)
    with dest.open("xb") as out, checkpoint.open("rb") as source:
        shutil.copyfileobj(source, out)
    digest = sha(dest)
    if digest != sha(checkpoint):
        raise ValueError(dest)
    rows = list(map(json.loads, (directory / "metrics.jsonl").read_text().splitlines()))
    if [r["env_steps"] for r in rows] != [i * 48000 for i in range(1, stop + 1)]:
        raise ValueError("Missing or repeated training progress")
    for row in rows:
        if "architecture" in plan:
            validate_learning(row)
        if (
            row["frozen.shared_games"] != 48
            or row["frozen.supplemental_games"] != 48
            or any(row[f"frozen.opponent_{i}_games"] != 48 / task["pool"] for i in range(task["pool"]))
        ):
            raise ValueError("Unexpected opponent exposure")
    record = dict(
        tag=name,
        update=stop,
        steps=stop * 48000,
        revision=plan["revision"],
        job=os.environ["SLURM_JOB_ID"],
        state_sha256=digest,
        run_id=state["train_run_id"],
        model=str(model),
        model_sha256=sha(model),
        sidecar_sha256=sha(sidecar(model)),
        argv=argv,
    )
    with receipt.open("x") as out:
        json.dump(record, out, indent=2)
    print(f"Verified {receipt}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
