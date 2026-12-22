import copy
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from safetensors.numpy import save_file

from jaxborg.blue_observation_contract import enhanced_obs_version
from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation import non_pbt_red
from jaxborg.evaluation.matchup_runner import MatchupEvaluation
from jaxborg.recipe import load


def write_model(root, recipe, seed, *, tag=None):
    tag = tag or f"{recipe['meta']['name']}_seed{seed}"
    path = root / f"{recipe['algorithm']}_jax" / tag / f"model_{tag}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = copy.deepcopy(recipe)
    batch = recipe["jax"]["num_envs"] * recipe["train"]["episode_length"]
    steps = recipe["train"]["total_timesteps"] // batch * batch
    saved["run"] = {
        "seed": seed,
        "total_steps": steps,
        "train_run_id": tag,
        "backend": "jax",
        "blue_observation_version": enhanced_obs_version(recipe),
    }
    metadata = {
        "backend": "jax",
        "schema_version": 1,
        "provenance": {"recipe": recipe["meta"]["name"], **saved["run"]},
        "policies": {team: {"trainable": True} for team in ("blue", "red")},
    }
    save_file({"dummy": np.zeros(1, dtype=np.float32)}, str(path), metadata={"jaxborg_bundle": json.dumps(metadata)})
    path.with_name(f"recipe_{tag}.yaml").write_text(yaml.safe_dump(saved))
    return path


@pytest.fixture
def pool(tmp_path):
    baseline = load("cotraining_lstm_unaligned")
    for seed in (42, 100, 200):
        write_model(tmp_path, baseline, seed)
    return baseline


@pytest.mark.parametrize("prefix", ["cotraining", "blue"])
@pytest.mark.parametrize("diverse", ["", "_env_diversity"])
def test_plan_uses_same_held_out_control_reds_for_all_pbt_conditions(tmp_path, pool, prefix, diverse):
    recipe = load(f"{prefix}_lstm{diverse}_unaligned_pbt_2575")
    blue = write_model(tmp_path, recipe, 42)
    saved, reds, provenance = non_pbt_red.build_plan(blue, recipe, pool, tmp_path, (42, 100, 200))
    assert [read_sidecar(red)["run"]["seed"] for red in reds] == [100, 200]
    assert saved["run"] == read_sidecar(blue)["run"]
    assert saved["eval"]["cross_seed_play"]["max_checkpoints"] == 7
    assert saved["eval"]["topology_generation"]["seed_start"] == 100
    assert saved["eval"]["topology_generation"]["count"] == 10
    assert saved["eval"]["topology_sampling"] == "exhaustive"
    assert provenance["recipe"] == "cotraining_lstm_unaligned"
    assert {entry["steps"] for entry in provenance["models"]} == {69_984_000}
    assert all(len(entry["sha256"]) == 64 for entry in provenance["models"])


def test_missing_and_duplicate_reference_seeds_fail(tmp_path, pool):
    with pytest.raises(ValueError, match="Missing completed.*300"):
        non_pbt_red.discover_red_pool(pool, tmp_path, (42, 300))
    write_model(tmp_path, pool, 42, tag="duplicate")
    with pytest.raises(ValueError, match="Ambiguous red seed 42"):
        non_pbt_red.discover_red_pool(pool, tmp_path, (42, 100))
    assert set(non_pbt_red.discover_red_pool(pool, tmp_path, (42, 100), tag="cotraining*")) == {42, 100}


@pytest.mark.parametrize(
    "change,error", [("population", "without PBT"), ("reward", "unaligned"), ("diversity", "non-diverse")]
)
def test_rejects_incorrect_reference_conditions(tmp_path, pool, change, error):
    bad = copy.deepcopy(pool)
    if change == "population":
        bad["train"]["opponent_population"] = load("cotraining_lstm_unaligned_pbt_5050")["train"]["opponent_population"]
    elif change == "reward":
        bad["train"]["reward"]["name"] = "shaping"
    else:
        bad["train"]["topology_generation"]["count"] = 100
    with pytest.raises(ValueError, match=error):
        non_pbt_red.discover_red_pool(bad, tmp_path, (42, 100))


def test_rejects_saved_pbt_red_mislabeled_as_control(tmp_path, pool):
    stale = copy.deepcopy(pool)
    stale["train"]["opponent_population"] = load("cotraining_lstm_unaligned_pbt_5050")["train"]["opponent_population"]
    write_model(tmp_path, stale, 42)
    with pytest.raises(ValueError, match="without PBT"):
        non_pbt_red.discover_red_pool(pool, tmp_path, (42, 100))


def test_eval_topologies_must_be_held_out_from_actual_training(tmp_path, pool):
    recipe = load("cotraining_lstm_env_diversity_unaligned_pbt_5050")
    blue = write_model(tmp_path, recipe, 42)
    recipe["eval"]["topology_generation"]["seed_start"] = 50
    with pytest.raises(ValueError, match="overlap"):
        non_pbt_red.build_plan(blue, recipe, pool, tmp_path, (42, 100, 200))


def test_cli_dry_run_writes_nothing_and_execution_selects_new_suite(tmp_path, pool, monkeypatch, capsys):
    recipe = load("blue_lstm_unaligned_pbt_5050")
    blue = write_model(tmp_path, recipe, 42)
    args = ["--model", str(blue), "--red-recipe", "cotraining_lstm_unaligned", "--red-exp-dir", str(tmp_path)]
    before = set(tmp_path.rglob("*"))
    non_pbt_red.main([*args, "--dry-run"])
    assert set(tmp_path.rglob("*")) == before
    assert {model["seed"] for model in json.loads(capsys.readouterr().out)["models"]} == {100, 200}
    calls = []
    monkeypatch.setattr(non_pbt_red, "run_cross_seed_play", lambda *a, **kw: calls.append((a, kw)))
    non_pbt_red.main(args)
    assert calls[0][1]["suite"] == "non_pbt_red"
    assert {Path(path).parent.name for path in calls[0][0][1]} == {
        "cotraining_lstm_unaligned_seed100",
        "cotraining_lstm_unaligned_seed200",
    }


def test_diverse_red_pool_requires_100_training_topologies(tmp_path, pool):
    with pytest.raises(ValueError, match="100 training topologies"):
        non_pbt_red.discover_red_pool(pool, tmp_path, (42, 100), diverse=True)


@pytest.mark.parametrize("family", ["ippo", "mappo"])
@pytest.mark.parametrize("diversity", ["", "_env_diversity"])
def test_diverse_red_cli_logs_separate_curves_for_all_requested_checkpoints(
    tmp_path, monkeypatch, capsys, family, diversity
):
    recipe = load(f"cotraining_{family}{diversity}_unaligned_pbt_5050_even")
    control = load(f"cotraining_{family}_env_diversity_unaligned")
    for seed in (42, 100, 200):
        write_model(tmp_path, control, seed)
    job = next(job for job in recipe["eval"]["after_training"] if job["name"] == "diverse-non-pbt-red")
    args = [
        arg.format(recipe=recipe["meta"]["name"], non_pbt_red_exp_dir=tmp_path, non_pbt_red_seeds="42,100,200")
        for arg in job["args"]
    ]
    non_pbt_red.main([*args, "--check-pool"])
    assert set(json.loads(capsys.readouterr().out)) == {"42", "100", "200"}

    blue = write_model(tmp_path, recipe, 42)
    run = read_sidecar(blue)["run"]
    stride = recipe["jax"]["checkpoint_every_updates"] * recipe["jax"]["num_envs"] * recipe["train"]["episode_length"]
    steps = list(range(stride, run["total_steps"], stride))
    assert len(steps) + 1 == int(args[args.index("--max-checkpoints") + 1]) == 9
    assert run["total_steps"] == 69_984_000
    for step in steps:
        checkpoint = blue.with_name(f"checkpoint_{step}.safetensors")
        checkpoint.touch()
        checkpoint.with_name(f"recipe_{checkpoint.stem}.yaml").write_text(
            yaml.safe_dump({"run": {**run, "total_steps": step}})
        )

    monkeypatch.setenv("JAXBORG_EXP_DIR", str(tmp_path))
    monkeypatch.setattr("jaxborg.recipe.project_eval", lambda recipe, **kwargs: non_pbt_red.project_eval(recipe))
    logged = {}

    def evaluate(*args, **kwargs):
        return MatchupEvaluation(blue_returns=[1.0], red_returns=[-1.0], episode_seeds=[1000], policies={})

    def attach(run_id, metrics, *, step):
        logged[step] = metrics

    monkeypatch.setattr(
        non_pbt_red,
        "run_cross_seed_play",
        partial(non_pbt_red.run_cross_seed_play, evaluate_fn=evaluate, attach_metrics_fn=attach),
    )
    non_pbt_red.main([*args, "--model", str(blue)])
    (output,) = (tmp_path / "eval").glob("model_*_diverse_non_pbt_red_*.jsonl")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    summaries = [row for row in rows if row["eval_name"] == "diverse_non_pbt_red_summary"]
    assert [row["blue_step"] for row in summaries] == [*steps, run["total_steps"]]
    assert all(row["red_train_seeds"] == [100, 200] for row in summaries)
    assert list(logged) == [*steps, run["total_steps"]]
    assert all("eval.diverse_non_pbt_red.blue.mean_reward" in metrics for metrics in logged.values())


@pytest.mark.parametrize("root", [None, "", " "])
def test_cli_defaults_to_repository_reference_directory(tmp_path, monkeypatch, capsys, root):
    monkeypatch.chdir(tmp_path)
    if root is None:
        monkeypatch.delenv("JAXBORG_NON_PBT_RED_EXP_DIR", raising=False)
    else:
        monkeypatch.setenv("JAXBORG_NON_PBT_RED_EXP_DIR", root)
    calls = []

    def discover(red_recipe, exp_dir, seeds, *, tag, diverse):
        assert not diverse
        calls.append(exp_dir)
        return {}

    monkeypatch.setattr(non_pbt_red, "discover_red_pool", discover)
    non_pbt_red.main(["--red-recipe", "cotraining_lstm_unaligned", "--check-pool"])
    expected = Path(__file__).resolve().parents[2] / "jaxborg-alignment-full" / "unaligned"
    assert calls == [str(expected)]
    assert json.loads(capsys.readouterr().out) == {}


@pytest.mark.parametrize("override", [False, True])
def test_cli_reference_directory_override_and_environment(tmp_path, pool, monkeypatch, capsys, override):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JAXBORG_NON_PBT_RED_EXP_DIR", str(tmp_path / "unused") if override else ".")
    monkeypatch.setenv("JAXBORG_NON_PBT_RED_SEEDS", "42 100 200")
    args = ["--red-recipe", "cotraining_lstm_unaligned", "--check-pool"]
    if override:
        args += ["--red-exp-dir", "."]
    non_pbt_red.main(args)
    assert set(json.loads(capsys.readouterr().out)) == {"42", "100", "200"}


@pytest.mark.parametrize("configured", [False, True])
def test_post_training_records_default_or_configured_reference_directory(tmp_path, monkeypatch, configured):
    from jaxborg.evaluation.post_training import run_configured_evaluations_after_training

    monkeypatch.delenv("JAXBORG_SKIP_POST_TRAINING_EVAL", raising=False)
    monkeypatch.delenv("JAXBORG_NON_PBT_RED_EXP_DIR", raising=False)
    monkeypatch.setenv("JAXBORG_NON_PBT_RED_SEEDS", "42 100 200")
    if configured:
        monkeypatch.setenv("JAXBORG_NON_PBT_RED_EXP_DIR", str(tmp_path / "baselines"))
    recipe = load("blue_lstm_unaligned_pbt_5050")
    recipe["eval"]["checkpoint_scripted_reds"] = False
    recipe["eval"]["after_training"] = [recipe["eval"]["after_training"][-1]]
    model = write_model(tmp_path, recipe, 42)
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    run_configured_evaluations_after_training(model, recipe, run_subprocess=run)
    assert len(calls) == 1
    expected = (
        tmp_path / "baselines"
        if configured
        else Path(__file__).resolve().parents[2] / "jaxborg-alignment-full" / "unaligned"
    )
    assert calls[0][calls[0].index("--red-exp-dir") + 1] == str(expected)
    assert calls[0][calls[0].index("--red-train-seeds") + 1] == "42,100,200"
