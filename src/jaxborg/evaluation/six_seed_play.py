"""Export one Blue checkpoint history against the five other training seeds."""

from __future__ import annotations

import hashlib
import json
import math
import time
from functools import partial
from pathlib import Path
from statistics import mean

from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation.cross_seed_play import CrossSeedPlaySettings, run_cross_seed_play
from jaxborg.evaluation.matchup_runner import MatchupEvaluationContext, evaluate_matchup
from jaxborg.evaluation.play_priors import _periodic_step_stride, find_periodic_checkpoints, with_final_checkpoint
from jaxborg.recipe import project_eval


def _play_recipe(blue, recipe, suite):
    saved = read_sidecar(blue)
    saved["eval"] = dict(recipe["eval"])
    if suite in ("non_pbt_red", "diverse_non_pbt_red"):
        # Same protocol as non_pbt_red.build_plan, including Blue-only PBT
        # recipes which have no learned Red of their own.
        jobs = [j for j in saved["eval"]["after_training"] if j["name"] == suite.replace("_", "-")]
        if len(jobs) != 1:
            raise ValueError(f"Missing or ambiguous {suite} job for {blue}")
        args = jobs[0]["args"]
        maximum = int(args[args.index("--max-checkpoints") + 1])
        saved["eval"]["cross_seed_play"] = {"enabled": True, "max_checkpoints": maximum}
    elif suite != "cross_seed_play":
        raise ValueError(f"Unknown fixed-Red suite: {suite}")
    settings = CrossSeedPlaySettings.from_recipe(saved)
    if not settings.enabled:
        raise ValueError(f"Disabled {suite} for {blue}")
    return saved, settings


def _identity(recipe, step):
    run = recipe["run"]
    return dict(recipe=recipe["meta"]["name"], seed=run["seed"], total_steps=step, train_run_id=run["train_run_id"])


def _compatible(row, expected, blue_id, red_id, blue_hash, red_hash):
    """Older files can have moved paths. Require both embedded bundle identities."""
    if any(row.get(k) != v for k, v in expected.items()):
        return False
    if row["checkpoint_step"] != blue_id["total_steps"] or row["red_step"] != red_id["total_steps"]:
        return False
    for team, identity in (("blue", blue_id), ("red", red_id)):
        if not identity["train_run_id"] or row["policies"][team]["bundle_provenance"] != identity:
            return False
    provenance = row.get("opponent_provenance") or {}
    if "blue_sha256" in provenance and provenance["blue_sha256"][str(row["blue_step"])] != blue_hash:
        return False
    if "models" in provenance:
        hashes = {m["seed"]: m["sha256"] for m in provenance["models"]}
        if hashes.get(red_id["seed"]) != red_hash:
            return False
    returns = row["per_episode_blue_returns"]
    scores = row["per_episode_cia"]
    return (
        len(returns) == len(scores) == expected["n_episodes"]
        and all(math.isfinite(value) for value in returns)
        and all(math.isfinite(ep[k]) for ep in scores for k in ("c", "i", "a"))
        and row["per_episode_red_returns"] == [-v for v in returns]
        and row["mean_reward"] == mean(returns)
    )


def _read_pairs(paths, expected, blues, reds, blue_hashes, red_hashes):
    """Keep one compatible row per matchup. Interrupted writes may end mid-line."""
    rows = {}
    for path in paths:
        if not path.is_file():
            continue
        with path.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    step, seed = row["blue_step"], row["red_train_seed"]
                    if (step, seed) in rows:
                        continue
                    if _compatible(row, expected, blues[step], reds[seed], blue_hashes[str(step)], red_hashes[seed]):
                        rows[step, seed] = row
                except (KeyError, TypeError, ValueError):
                    # Summary, obsolete settings or an incomplete row. Recompute
                    # the missing pair instead of carrying forward old averages.
                    continue
    return rows


def run_play(
    *,
    blue: Path,
    reds: dict[int, Path],
    recipe: dict,
    suite: str,
    output: Path,
    dry_run: bool = False,
    context: MatchupEvaluationContext | None = None,
) -> Path:
    """Write a separate, restartable JSONL, leaving earlier metrics and plots untouched."""
    blue = blue.resolve()
    saved, settings = _play_recipe(blue, recipe, suite)
    run = saved["run"]
    if len(reds) != 5 or run["seed"] in reds:
        raise ValueError("Expected five distinct other-seed Reds")
    red_ids = {}
    for seed, path in sorted(reds.items()):
        red = read_sidecar(path)
        if red["run"]["seed"] != seed:
            raise ValueError(f"Red seed mismatch for {path}")
        red_ids[seed] = _identity(red, red["run"]["total_steps"])
    checkpoints = with_final_checkpoint(find_periodic_checkpoints(blue, saved), blue, saved, setting=suite)
    stride = _periodic_step_stride(saved, "jax")
    steps = [*range(stride, run["total_steps"], stride), run["total_steps"]]
    if [cp.steps for cp in checkpoints] != steps or len(steps) > settings.max_checkpoints:
        raise ValueError(f"Expected all {len(steps)} checkpoints of {blue} in {suite}")

    legacy = "cross_seed" if suite == "cross_seed_play" else suite
    history = sorted((blue.parents[2] / "eval").glob(f"{blue.stem}_{legacy}_*.jsonl"), reverse=True)
    if output.resolve() in history:
        raise ValueError("Use a separate output for six-seed results")
    projection = project_eval(saved, materialize_topologies=not dry_run)
    total = len(checkpoints) * len(reds)
    if dry_run:
        print(f"{suite}: {total} pairs, Blue {run['seed']} vs Reds {sorted(reds)} -> {output}")
        return output

    context = context if context is not None else MatchupEvaluationContext()
    cases = context.evaluation_cases(projection["TOPOLOGY_BANK"], settings.seeds, settings.episodes_per_seed)
    expected = {
        "eval_name": suite,
        "suite": suite,
        "recipe_name": recipe["meta"]["name"],
        "train_seed": run["seed"],
        "train_run_id": run["train_run_id"],
        "policy_backend": "jax",
        "variant": projection["EVAL_VARIANT"].name,
        "cia_config": projection["CIA"],
        "topology_sampling": projection["TOPOLOGY_SAMPLING"],
        "seeds": list(settings.seeds),
        "episodes_per_seed": settings.episodes_per_seed,
        "stochastic": not settings.deterministic,
        "n_episodes": len(cases),
        "per_episode_seeds": [c.episode_seed for c in cases],
        "episode_topology_fingerprints": [c.topology_fingerprint for c in cases],
        "episode_role_map_ids": [c.role_map_id for c in cases],
    }
    blue_ids = {step: _identity(saved, step) for step in steps}
    blue_hashes = {str(cp.steps): hashlib.sha256(cp.path.read_bytes()).hexdigest() for cp in checkpoints}
    red_hashes = {seed: hashlib.sha256(path.read_bytes()).hexdigest() for seed, path in reds.items()}
    provenance = {
        "recipe": next(iter(red_ids.values()))["recipe"],
        "blue_sha256": blue_hashes,
        "models": [
            {"seed": s, "path": str(reds[s]), "steps": r["total_steps"], "sha256": red_hashes[s]}
            for s, r in red_ids.items()
        ],
    }
    # Every attempt gets a fresh staging file. A second interruption cannot
    # truncate rows saved by the first attempt. Only publish a complete file.
    prefix = f".{output.name}."
    interrupted = sorted(output.parent.glob(f"{prefix}*.partial"))
    rows = _read_pairs([output, *interrupted, *history], expected, blue_ids, red_ids, blue_hashes, red_hashes)
    print(f"{suite} {blue.stem}: reusing {len(rows)}/{total} pairs", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Follow the same umask as the rest of the shared experiment directory.
    staging = output.with_name(f"{prefix}{time.time_ns()}.partial")
    staging.touch(mode=0o666, exist_ok=False)
    try:
        run_cross_seed_play(
            blue,
            list(reds.values()),
            saved,
            suite=suite,
            output=staging,
            evaluate_fn=partial(evaluate_matchup, context=context),
            opponent_provenance=provenance,
            publish=False,
            cached_rows=rows,
        )
    finally:
        # Reuse the JIT environment across a worker's tasks without retaining
        # every prior model on the GPU.
        context.policies.clear()
    staging.replace(output)
    for path in interrupted:
        path.unlink(missing_ok=True)
    return output
