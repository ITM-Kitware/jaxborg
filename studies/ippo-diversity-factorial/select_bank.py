"""Select the fixed training pool, pure controls and held-out opponents from resolved recipes."""

import argparse
import json
from pathlib import Path

import yaml
from study import PILOT, SEEDS, sha


def select(directory, seed, maps, steps, *, mixed=False):
    suffix = "_env_diversity" if maps == 100 else ""
    label = "_pbt_5050_even" if mixed else ""
    tag = f"cotraining_ippo{suffix}_unaligned{label}_seed{seed}"
    base = directory / "ippo_jax" / tag
    stem = f"model_{tag}" if steps == 69984000 else f"checkpoint_{steps}"
    model = base / f"{stem}.safetensors"
    sidecar = base / f"recipe_{stem.removeprefix('model_')}.yaml"
    data = yaml.safe_load(sidecar.read_text())
    train, run = data["train"], data["run"]
    generation = train["topology_generation"]
    if (
        data["algorithm"] != "ippo"
        or run["seed"] != seed
        or run["total_steps"] != steps
        or train["teams"] != "both"
        or data["arch"]["name"] != "shared"
        or [generation[k] for k in ("seed_start", "count", "op_zone_servers")] != [0, maps, 3]
        or bool((train.get("opponent_population") or {}).get("enabled")) != mixed
    ):
        raise ValueError(sidecar)
    return dict(
        path=str(model),
        sha256=sha(model),
        seed=seed,
        maps=maps,
        steps=steps,
        sidecar_sha256=sha(sidecar),
        training_revision=run["git_commit"],
        run_id=run["train_run_id"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    base = a.archive.resolve()
    bank = dict(
        frozen=[select(base / "pbt", seed, 100, 69984000, mixed=True) for seed in SEEDS],
        controls=[select(base / "ippo", seed, n, PILOT * 48000) for n in (1, 100) for seed in SEEDS],
        test=[select(base / "ippo", seed, n, 69984000) for n in (1, 100) for seed in SEEDS],
    )
    if len({x["sha256"] for group in bank.values() for x in group}) != 15:
        raise ValueError("Repeated checkpoint")
    with a.output.open("x") as out:
        json.dump(bank, out, indent=2)


if __name__ == "__main__":
    main()
