"""Extend paired environment-diversity results across two training seed groups."""

import json
import math
from functools import partial
from pathlib import Path

from jaxborg.evaluation.cia.fixed_topology import build_evaluation_cases
from jaxborg.evaluation.env_diversity import build_plan, run_comparison
from jaxborg.evaluation.env_diversity_config import EnvDiversitySettings
from jaxborg.recipe import project_eval


def _compatible_models(source, plan):
    """Keep only identical checkpoint files evaluated with the current protocol."""
    for key in (
        "schema_version",
        "episode_seed_scheme",
        "seeds",
        "episodes_per_seed",
        "deterministic",
        "episodes_per_matchup",
    ):
        if source.get(key) != plan[key]:
            return set()
    previous = project_eval(source["eval_recipe"])
    current = project_eval(plan["eval_recipe"])
    if any(previous[key] != current[key] for key in ("EVAL_VARIANT", "CIA", "TOPOLOGY_SAMPLING")):
        return set()
    # The topology bank can move. Check its contents and assigned roles per
    # episode below, independently of the snapshot paths in the old manifest.
    expected = {model["path"]: model for model in plan["models"]}
    return {
        model["path"]
        for model in source["models"]
        if model["path"] in expected
        and all(model[key] == expected[model["path"]][key] for key in ("condition", "seed", "steps", "sha256"))
    }


def _reusable_rows(directory, plan):
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        return {}
    try:
        source = json.loads(manifest.read_text())
        compatible = _compatible_models(source, plan)
        matchups = {m["id"]: m for m in source["matchups"]}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        print(f"Skipping invalid comparison manifest {manifest} ({error})")
        return {}
    rows = {}
    for matchup in plan["matchups"]:
        key = matchup["id"]
        if matchups.get(key) != matchup or not {matchup["blue_path"], matchup["red_path"]} <= compatible:
            continue
        path = directory / f"{key}.json"
        if not path.is_file():
            continue
        try:
            row = json.loads(path.read_text())
            if any(row.get(k) != v for k, v in {**matchup, **plan["evaluation_cases"]}.items()):
                continue
            if any(
                len(row[k]) != plan["episodes_per_matchup"] for k in ("blue_returns", "red_returns", "per_episode_cia")
            ):
                continue
            scores = [ep[axis] for ep in row["per_episode_cia"] for axis in ("c", "i", "a")]
            if not all(math.isfinite(value) for value in row["blue_returns"] + row["red_returns"] + scores):
                continue
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            print(f"Skipping invalid comparison result {path} ({error})")
            continue
        row["reused_from"] = {"path": str(path), "git_commit": source.get("git_commit")}
        rows[key] = row
    return rows


def run_diversity(
    *,
    fixed: dict,
    diverse: dict,
    root: Path,
    seeds: tuple[int, ...],
    output_dir: Path,
    checkpoint_step: int | None,
    dry_run: bool = False,
    context=None,
):
    """Run one final or periodic comparison without writing to either source."""
    settings = EnvDiversitySettings.from_recipe(diverse)
    if not settings.enabled or settings.baseline_recipe != fixed["meta"]["name"]:
        raise ValueError("Choose the fixed control named by eval.env_diversity.baseline_recipe")
    if len(seeds) != 6 or len(set(seeds)) != 6:
        raise ValueError("The paired comparison requires six training seeds")
    name = diverse["meta"]["name"]
    folder = f"env_diversity_{name}" + (f"_{checkpoint_step}" if checkpoint_step is not None else "")
    evaluation = root.resolve() / "eval"
    new_group = "seeds-" + "-".join(map(str, seeds[3:]))
    sources = {evaluation / folder, evaluation / new_group / folder}
    output = Path(output_dir).resolve()
    if output in sources:
        raise ValueError("Use a separate output directory for six-seed results")
    plan = build_plan(
        fixed,
        diverse,
        root,
        train_seeds=seeds,
        baseline_tag=f"{fixed['meta']['name']}_seed*",
        diverse_tag=f"{name}_seed*",
        checkpoint_step=checkpoint_step,
        seeds=settings.seeds,
        episodes_per_seed=settings.episodes_per_seed,
        deterministic=settings.deterministic,
    )
    bank = project_eval(fixed, materialize_topologies=not dry_run)["TOPOLOGY_BANK"]
    rows = {}
    if not dry_run or all(Path(path).is_file() for path in bank):
        cases = build_evaluation_cases(bank, settings.seeds, settings.episodes_per_seed)
        plan["evaluation_cases"] = {
            "episode_seeds": [case.episode_seed for case in cases],
            "episode_topology_fingerprints": [case.topology_fingerprint for case in cases],
            "episode_role_map_ids": [case.role_map_id for case in cases],
        }
        for source in sorted(sources):
            rows.update(_reusable_rows(source, plan))
    total = len(plan["matchups"])
    print(
        f"{folder}: {total} matchups, {len(rows)} reusable from prior comparisons, "
        f"{total - len(rows)} remaining before resume"
    )
    if dry_run:
        return plan
    evaluate = None
    if context is not None:
        from jaxborg.evaluation.matchup_runner import evaluate_matchup

        evaluate = partial(evaluate_matchup, context=context)
    return run_comparison(
        plan, output, resume=(output / "manifest.json").is_file(), reusable_rows=rows, evaluate_fn=evaluate
    )
