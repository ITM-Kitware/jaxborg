"""PBT Blue histories versus held-out non-PBT Reds trained on one or 100 topologies."""

from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation.cross_seed_play import run_cross_seed_play, validate_cross_seed_pool
from jaxborg.evaluation.env_diversity import discover_models
from jaxborg.evaluation.play_priors import _parse_seeds
from jaxborg.opponent_population import OpponentPopulationSettings
from jaxborg.recipe import REPO_ROOT, load, project_eval, team_recipe


def pool_defaults():
    """Shared defaults for CLI discovery and recorded post-training commands."""
    root = os.environ.get("JAXBORG_NON_PBT_RED_EXP_DIR")
    seeds = os.environ.get("JAXBORG_NON_PBT_RED_SEEDS", "42 100 200")
    if not root or not root.strip():
        root = REPO_ROOT / "jaxborg-alignment-full" / "unaligned"
    return str(Path(root).expanduser().resolve()), ",".join(seeds.replace(",", " ").split())


def validate_red_recipe(recipe, *, diverse=False):
    train = recipe["train"]
    if train.get("teams") != "both" or OpponentPopulationSettings.from_config(train.get("opponent_population")):
        raise ValueError("Reference Red must be cotrained without PBT")
    if train.get("adaptive_updates") or train.get("alignment_reward_type", "bonus") != "bonus":
        raise ValueError("Reference Red must use the ordinary non-PBT cotraining control")
    if train.get("reward", {}).get("name") != "default":
        raise ValueError("Reference Red must be unaligned (default reward)")
    topology = train.get("topology_generation", {})
    if diverse and topology.get("count") != 100:
        raise ValueError("Diverse reference Red must have 100 training topologies")
    if not diverse and topology.get("count") != 1:
        raise ValueError("Reference Red must be non-diverse (one training topology)")


def discover_red_pool(red_recipe, exp_dir, train_seeds, *, tag="*", diverse=False):
    validate_red_recipe(red_recipe, diverse=diverse)
    seeds = tuple(train_seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Non-PBT Red pool requires at least two distinct training seeds")
    models, notes = discover_models(red_recipe, "red", exp_dir, tag=tag)
    missing = sorted(set(seeds) - models.keys())
    if missing:
        raise ValueError(f"Missing completed non-PBT Red training seeds {missing} under {exp_dir}. {'; '.join(notes)}")
    selected = {seed: models[seed] for seed in seeds}
    for model in selected.values():
        validate_red_recipe(model.recipe, diverse=diverse)
        if team_recipe(model.recipe, "red")["arch"] != team_recipe(red_recipe, "red")["arch"]:
            raise ValueError(f"Reference Red architecture differs from its control: {model.path}")
    return selected


def build_plan(model, recipe, red_recipe, exp_dir, train_seeds, *, tag="*", max_checkpoints=7, diverse=False):
    """Validate provenance and exclude Blue's training seed before any simulation."""
    saved = copy.deepcopy(read_sidecar(model))
    if OpponentPopulationSettings.from_config(saved["train"].get("opponent_population")) is None:
        raise ValueError("Expected a PBT-trained Blue checkpoint")
    if saved["algorithm"] != red_recipe["algorithm"]:
        raise ValueError("Blue and reference Red must use the matching model family")
    # Compare actors through the configured Red architecture (Blue-only MAPPO
    # need not contain Red overrides). IPPO's cell distinguishes LSTM from MLP.
    for key in ("name", "cell", "trunk", "hidden_dim", "hidden_layers"):
        if team_recipe(saved, "red")["arch"].get(key) != team_recipe(red_recipe, "red")["arch"].get(key):
            raise ValueError("Blue and reference Red must use the matching model family")
    saved["eval"] = copy.deepcopy(recipe["eval"])
    saved["eval"]["cross_seed_play"] = {
        "enabled": True,
        "max_checkpoints": max_checkpoints,
        "seeds": "1000-1009",
        "episodes_per_seed": 1,
        "deterministic": False,
        "required": True,
    }
    projection = project_eval(saved)
    pool = discover_red_pool(red_recipe, exp_dir, train_seeds, tag=tag, diverse=diverse)
    selected = {seed: red for seed, red in pool.items() if seed != saved["run"]["seed"]}
    reds = validate_cross_seed_pool(model, [red.path for red in selected.values()])
    for red in selected.values():
        candidate = copy.deepcopy(red.recipe)
        candidate["eval"] = saved["eval"]
        if project_eval(candidate)["EVAL_VARIANT"] != projection["EVAL_VARIANT"]:
            raise ValueError("Blue and reference Red have incompatible evaluation rules")
    provenance = {
        "recipe": red_recipe["meta"]["name"],
        "exp_dir": str(Path(exp_dir).resolve()),
        "models": [
            {"seed": red.seed, "path": red.path, "steps": red.steps, "sha256": red.sha256} for red in selected.values()
        ],
    }
    return saved, reds, provenance


def main(argv=None):
    root, seeds = pool_defaults()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Final PBT Blue bundle; its periodic checkpoints are included")
    parser.add_argument("--recipe", help="Evaluation recipe override; defaults to the Blue sidecar")
    parser.add_argument("--red-recipe", required=True, help="Unaligned, non-PBT cotraining recipe")
    parser.add_argument(
        "--diverse", action="store_true", help="Use Red controls trained on 100 topologies (default: one)"
    )
    parser.add_argument(
        "--red-exp-dir",
        default=root,
        help=(
            "Reference experiment directory; defaults to JAXBORG_NON_PBT_RED_EXP_DIR when set, "
            "otherwise <repo>/jaxborg-alignment-full/unaligned"
        ),
    )
    parser.add_argument("--red-train-seeds", default=seeds)
    parser.add_argument("--red-tag", default="*", help="Run-directory glob to disambiguate baseline reruns")
    parser.add_argument("--max-checkpoints", type=int, default=7)
    parser.add_argument("--output", help="JSONL output path; default: EXP_DIR/eval")
    parser.add_argument("--check-pool", action="store_true", help="Validate the reference pool without a Blue model")
    parser.add_argument(
        "--dry-run", action="store_true", help="Validate and print the selected pool without simulation"
    )
    args = parser.parse_args(argv)
    if args.max_checkpoints < 1:
        parser.error("--max-checkpoints must be positive")
    if not args.check_pool and not args.model:
        parser.error("--model is required unless --check-pool is used")
    try:
        red_recipe = load(args.red_recipe)
        train_seeds = _parse_seeds(",".join(args.red_train_seeds.replace(",", " ").split()))
        if args.check_pool:
            pool = discover_red_pool(red_recipe, args.red_exp_dir, train_seeds, tag=args.red_tag, diverse=args.diverse)
            print(json.dumps({seed: red.path for seed, red in pool.items()}, indent=2))
            return
        recipe = load(args.recipe) if args.recipe else read_sidecar(args.model)
        saved, reds, provenance = build_plan(
            args.model,
            recipe,
            red_recipe,
            args.red_exp_dir,
            train_seeds,
            tag=args.red_tag,
            max_checkpoints=args.max_checkpoints,
            diverse=args.diverse,
        )
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps({"blue": args.model, "max_checkpoints": args.max_checkpoints, **provenance}, indent=2))
        return
    run_cross_seed_play(
        args.model,
        reds,
        saved,
        output=args.output,
        suite="diverse_non_pbt_red" if args.diverse else "non_pbt_red",
        opponent_provenance=provenance,
    )


if __name__ == "__main__":
    main()
