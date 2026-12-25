"""Evaluate 20.064M-step IPPO controls and trained defenders on paired frozen cases."""

import json
import os
import sys
from itertools import product
from pathlib import Path
from statistics import mean

import jax
import mlflow
from study import PILOT, SEEDS, read_plan, sha, sidecar

from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation.cia.fixed_topology import build_evaluation_cases
from jaxborg.evaluation.matchup_runner import COMPONENTS, MatchupEvaluationContext, evaluate_matchup
from jaxborg.mlflow_setup import configure
from jaxborg.recipe import eval_variant


def defender(root, plan, bank, maps, pool, seed):
    if pool == 0:
        (record,) = [r for r in bank["controls"] if (r["maps"], r["seed"]) == (maps, seed)]
        return Path(record["path"]), record["sha256"], record["sidecar_sha256"], record["run_id"]
    (i,) = [i for i, t in enumerate(plan["tasks"]) if (t["maps"], t["pool"], t["seed"]) == (maps, pool, seed)]
    rec = json.loads((root / "states" / f"{i}-{PILOT}.json").read_bytes())
    if rec["revision"] != plan["revision"] or rec["tag"] != plan["tasks"][i]["tag"] or rec["steps"] != PILOT * 48000:
        raise ValueError(rec)
    return Path(rec["model"]), rec["model_sha256"], rec["sidecar_sha256"], rec["run_id"]


def panel(root, bank, kind):
    ids = [0] if kind == "familiar" else list(range(100, 110))
    seeds = list(range(1000, 1120 if kind == "familiar" else 1010))
    paths = []
    for i in ids:
        spec = bank["layouts"][str(i)]
        f = root / "layouts" / spec["name"]
        if sha(f) != spec["sha256"]:
            raise ValueError(f)
        paths.append(f)
    cases = build_evaluation_cases(paths, seeds, 1)
    return paths, seeds, [(ids[c.topology_index], c.episode_seed, c.role_map_id, c.topology_fingerprint) for c in cases]


def main(root, index):
    plan = read_plan(root)
    bank = json.loads((root / "bank.json").read_bytes())
    pools = (1, 3) if "architecture" in plan else (0, 1, 3)
    maps, pool = list(product((1, 100), pools))[index]
    if jax.default_backend() != "gpu":
        raise RuntimeError("Batched scoring requires the requested GPU")
    os.environ["JAXBORG_EVAL_BATCH_SIZE"] = "120"
    configure(os.environ["JAXBORG_MLFLOW_EXPERIMENT"])
    context = MatchupEvaluationContext()
    target = root / "scores"
    target.mkdir(exist_ok=True)
    for kind in ("familiar", "new"):
        paths, seeds, cases = panel(root, bank, kind)
        for seed in SEEDS:
            blue, bhash, recipe_hash, run = defender(root, plan, bank, maps, pool, seed)
            recipe = read_sidecar(blue)
            variant = eval_variant(recipe)
            if (
                sha(blue) != bhash
                or sha(sidecar(blue)) != recipe_hash
                or recipe["run"]["total_steps"] != PILOT * 48000
                or recipe["run"]["train_run_id"] != run
                or variant.name != "cia_resilience"
                or variant.num_steps != 500
            ):
                raise ValueError(blue)
            for red in bank["test"]:
                if red["seed"] == seed:
                    continue
                opponent = Path(red["path"])
                if sha(opponent) != red["sha256"] or sha(sidecar(opponent)) != red["sidecar_sha256"]:
                    raise ValueError(opponent)
                name = f"{kind}-{maps}-{pool}-{seed}-{red['maps']}-{red['seed']}"
                dest = target / f"{name}.json"
                params = dict(
                    revision=plan["revision"],
                    bank=plan["bank"],
                    panel=kind,
                    blue_maps=maps,
                    pool=pool,
                    blue_seed=seed,
                    red_seed=red["seed"],
                    red_maps=red["maps"],
                    blue_sha256=bhash,
                    red_sha256=red["sha256"],
                    blue_run=run,
                    red_run=red["run_id"],
                    backend=jax.default_backend(),
                    jax=jax.__version__,
                    batch=120,
                    device=jax.devices()[0].device_kind,
                    sampled=True,
                )
                if dest.exists():
                    if json.loads(dest.read_bytes())["params"] != params:
                        raise ValueError(dest)
                    continue
                result = evaluate_matchup(
                    blue,
                    opponent,
                    backend="jax",
                    variant=variant,
                    seeds=seeds,
                    deterministic=False,
                    topology_path=paths,
                    topology_sampling="exhaustive",
                    cia=recipe["eval"]["cia"],
                    context=context,
                    collect_components=True,
                    progress=False,
                )
                games = []
                for case, rng, role, fp, reward, cia, parts in zip(
                    cases,
                    result.episode_seeds,
                    result.episode_role_map_ids,
                    result.episode_topology_fingerprints,
                    result.blue_returns,
                    result.per_episode_cia,
                    result.episode_components,
                    strict=True,
                ):
                    if case[1:] != (rng, role, fp) or reward != sum(parts[k] for k in COMPONENTS[:4]):
                        raise ValueError((name, case))
                    games.append(
                        dict(layout=case[0], seed=rng, role=role, fingerprint=fp, reward=reward, **cia, **parts)
                    )
                metrics = {k: mean(e[k] for e in games) for k in ("reward", "c", "i", "a", *COMPONENTS)}
                with mlflow.start_run(run_name=f"{root.name}-{name}") as active:
                    mlflow.log_params(params)
                    mlflow.log_metrics(metrics)
                    data = dict(
                        params=params,
                        job=os.environ["SLURM_JOB_ID"],
                        run_id=active.info.run_id,
                        policies=result.policies,
                        games=games,
                        metrics=metrics,
                    )
                    tmp = dest.with_suffix(".pending")
                    tmp.write_text(json.dumps(data, allow_nan=False) + "\n")
                    mlflow.log_dict(data, "evaluation.json")
                tmp.rename(dest)
                print(name, len(games), metrics, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
