#!/usr/bin/env python3
"""Evaluate seeds 42, 100 and 200 together with three new seeds from JAXBORG_SEEDS.

Set JAXBORG_SEEDS to three space-separated integers. Run --check before running
--worker 0, --worker 1 and --worker 2 to cover the full evaluation. Each worker
writes a separate subset of results under each experiment's eval/six_seeds.
"""

import argparse
import json
import os
from pathlib import Path
from typing import NamedTuple

from safetensors import safe_open

from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation.cross_seed_play import CrossSeedPlaySettings
from jaxborg.evaluation.env_diversity_config import EnvDiversitySettings
from jaxborg.evaluation.non_pbt_red import validate_red_recipe
from jaxborg.evaluation.post_training import PostTrainingEvalSettings
from jaxborg.recipe import load, training_teams

ORIGINAL = (42, 100, 200)


class Play(NamedTuple):
    blue: str
    red: str
    suite: str
    seed: int


class Comparison(NamedTuple):
    fixed: str
    diverse: str
    step: int | None


def steps(recipe):
    batch = recipe["jax"]["num_envs"] * recipe["train"]["episode_length"]
    final = recipe["train"]["total_timesteps"] // batch * batch
    stride = batch * recipe["jax"]["checkpoint_every_updates"]
    return [*range(stride, final, stride), final]


def plan(recipes, seeds):
    """Each play task produces one complete curve against the five other Reds."""
    plays, comparisons = [], []
    for name, recipe in recipes.items():
        if CrossSeedPlaySettings.from_recipe(recipe).enabled:
            plays.extend(Play(name, name, "cross_seed_play", seed) for seed in seeds)
        for job in PostTrainingEvalSettings.from_recipe(recipe).evaluations:
            if job.name not in ("non-pbt-red", "diverse-non-pbt-red"):
                continue
            red = job.args[job.args.index("--red-recipe") + 1]
            validate_red_recipe(recipes[red], diverse=job.name == "diverse-non-pbt-red")
            if recipes[red]["algorithm"] != recipe["algorithm"]:
                raise ValueError(f"Mismatched non-PBT control for {name}: {red}")
            plays.extend(Play(name, red, job.name.replace("-", "_"), seed) for seed in seeds)
        paired = EnvDiversitySettings.from_recipe(recipe)
        if paired.enabled:
            fixed = paired.baseline_recipe
            if steps(recipes[fixed]) != steps(recipe):
                raise ValueError(f"Checkpoint schedules differ for {name} and {fixed}")
            # The three-seed launchers pair the controls at final and PBT at every checkpoint.
            if recipe["train"].get("opponent_population"):
                comparisons.extend(Comparison(fixed, name, step) for step in steps(recipe)[:-1])
            comparisons.append(Comparison(fixed, name, None))
    return plays, comparisons


def check_model(path, recipe, seed):
    """Reject stale exports or a checkpoint from a different run before rollout."""
    schedule = steps(recipe)
    name = recipe["meta"]["name"]
    run_id = read_sidecar(path)["run"]["train_run_id"]
    for step in schedule:
        model = path if step == schedule[-1] else path.with_name(f"checkpoint_{step}.safetensors")
        saved = read_sidecar(model)
        for key in ("algorithm", "arch", "core", "train", "jax", "cage4_enhanced_obs"):
            if saved.get(key) != recipe.get(key):
                raise ValueError(f"Training setting {key} differs for {model}")
        with safe_open(str(model), framework="np") as weights:
            bundle = json.loads(weights.metadata()["jaxborg_bundle"])
        expected = {"seed": seed, "total_steps": step, "train_run_id": run_id}
        if (
            saved["meta"]["name"] != name
            or bundle["backend"] != "jax"
            or bundle["provenance"]["recipe"] != name
            or any(saved["run"][k] != v or bundle["provenance"][k] != v for k, v in expected.items())
            or any(not bundle["policies"][team]["trainable"] for team in training_teams(recipe))
        ):
            raise ValueError(f"Unexpected model provenance for {model}")


def run_worker(index, recipes, models, directories, plays, comparisons):
    from jaxborg.evaluation.matchup_runner import MatchupEvaluationContext
    from jaxborg.evaluation.six_seed_diversity import run_diversity
    from jaxborg.evaluation.six_seed_play import run_play

    # Pin whole Blue curves to a worker. No two workers write the same file.
    context = MatchupEvaluationContext()
    for blue, red, suite, seed in plays[index::3]:
        output = directories[blue] / "eval" / "six_seeds"
        run_play(
            blue=models[blue][seed],
            reds={s: path for s, path in models[red].items() if s != seed},
            recipe=recipes[blue],
            suite=suite,
            output=output / f"model_{blue}_seed{seed}_{suite}.jsonl",
            context=context,
        )
    for fixed, diverse, step in comparisons[index::3]:
        output = directories[diverse] / "eval" / "six_seeds"
        suffix = f"_{step}" if step is not None else ""
        run_diversity(
            fixed=recipes[fixed],
            diverse=recipes[diverse],
            root=directories[diverse],
            seeds=tuple(models[diverse]),
            checkpoint_step=step,
            output_dir=output / f"env_diversity_{diverse}{suffix}",
            context=context,
        )
        context.policies.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", action="append", nargs=2, type=Path, required=True, metavar=("YAML", "DIR"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Preview the plan even before training")
    mode.add_argument("--check", action="store_true", help="Require all model and checkpoint files")
    mode.add_argument("--worker", type=int, choices=range(3), help="Run one third of the plan on one allocated GPU")
    args = parser.parse_args(argv)
    new_seeds = tuple(map(int, os.environ.get("JAXBORG_SEEDS", "").split()))
    seeds = ORIGINAL + new_seeds
    if len(seeds) != 6 or len(set(seeds)) != 6:
        parser.error("Set JAXBORG_SEEDS to three new training seeds distinct from 42, 100 and 200")
    recipes = {path.stem: load(str(path)) for path, _ in args.experiment}
    directories = {path.stem: directory.resolve() for path, directory in args.experiment}
    if len(recipes) != len(args.experiment) or any(r["meta"]["name"] != name for name, r in recipes.items()):
        parser.error("Supply distinct configs with matching checkpoint names")
    plays, comparisons = plan(recipes, seeds)
    if any(directories[p.fixed] != directories[p.diverse] for p in comparisons):
        parser.error("Paired recipes must share an experiment directory")
    models = {}
    missing = []
    pending_original = {}
    for name in sorted({task.blue for task in plays} | {task.red for task in plays}):
        recipe = recipes[name]
        directory = directories[name]
        models[name] = {}
        for seed in seeds:
            tag = f"{name}_seed{seed}"
            path = directory / f"{recipe['algorithm']}_jax" / tag / f"model_{tag}.safetensors"
            models[name][seed] = path
            if not path.is_file():
                missing.append(path)
                if seed in ORIGINAL:
                    pending_original.setdefault(name, []).append(seed)
            elif args.check:
                check_model(path, recipe, seed)
    print(f"Six training seeds {seeds}, {len(plays)} five-opponent curves, {len(comparisons)} paired comparisons")
    print("Results go to eval/six_seeds within each corresponding experiment directory.")
    if args.dry_run:
        original_count = sum(map(len, pending_original.values()))
        print(f"Pending final models for evaluation: {original_count} original, {len(missing) - original_count} new")
        for name, training_seeds in pending_original.items():
            print(f"  Required from the original runs: {name} seeds {training_seeds}")
        print("The evaluation job checks all checkpoints before running.")
        return
    if missing:
        parser.error("Missing final models:\n" + "\n".join(map(str, missing)))
    if args.worker is not None:
        run_worker(args.worker, recipes, models, directories, plays, comparisons)


if __name__ == "__main__":
    main()
