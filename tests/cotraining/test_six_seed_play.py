"""Six-seed exports using fake bundles and an in-memory matchup evaluator."""

import json
from types import SimpleNamespace

import pytest
import yaml

from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation import six_seed_play as play
from jaxborg.evaluation.matchup_runner import MatchupEvaluation
from jaxborg.recipe import load, project_eval


def _model(root, name, seed, recipe, *, history=False):
    folder = root / "ippo_jax" / f"{name}_seed{seed}"
    folder.mkdir(parents=True)
    final = folder / f"model_{folder.name}.safetensors"
    stride = recipe["jax"]["checkpoint_every_updates"] * recipe["jax"]["num_envs"] * recipe["train"]["episode_length"]
    steps = 69_984_000
    for step in [*(range(stride, steps, stride) if history else ()), steps]:
        model = final if step == steps else folder / f"checkpoint_{step}.safetensors"
        model.write_text(f"{name} {seed} {step}")
        saved = {
            "meta": {"name": name},
            "run": {"train_run_id": f"run-{name}-{seed}", "seed": seed, "total_steps": step},
            "train": recipe["train"],
            "jax": recipe["jax"],
        }
        model.with_name(f"recipe_{model.stem.removeprefix('model_')}.yaml").write_text(yaml.safe_dump(saved))
    return final


@pytest.fixture
def setup_play(tmp_path, monkeypatch):
    calls = []

    def evaluate(blue, red, **kwargs):
        def provenance(path):
            sidecar = read_sidecar(path)
            return {"bundle_provenance": {"recipe": sidecar["meta"]["name"], **sidecar["run"]}}

        seed = read_sidecar(red)["run"]["seed"]
        calls.append((read_sidecar(blue)["run"]["total_steps"], seed))
        assert kwargs["seeds"] == list(range(1000, 1010))
        return MatchupEvaluation(
            blue_returns=[-seed],
            red_returns=[seed],
            episode_seeds=[1000],
            policies={"blue": provenance(blue), "red": provenance(red)},
            topology_sampling="exhaustive",
            cia_config=kwargs["cia"],
            per_episode_cia=[{"c": 0, "i": 0, "a": 0}],
            episode_role_map_ids=["role"],
            episode_topology_fingerprints=["layout"],
        )

    def prepare(name, suite, red_name):
        recipe = load(name)
        blue = _model(tmp_path / "original", name, 42, recipe, history=True)
        reds = {
            seed: _model(tmp_path / ("original" if seed < 300 else "new"), red_name, seed, recipe)
            for seed in (100, 200, 300, 400, 500)
        }
        context = play.MatchupEvaluationContext()
        case = SimpleNamespace(episode_seed=1000, topology_fingerprint="layout", role_map_id="role")
        monkeypatch.setattr(context, "evaluation_cases", lambda *_: [case])
        monkeypatch.setattr(play, "evaluate_matchup", evaluate)
        for path in ("jaxborg.recipe.project_eval", "jaxborg.evaluation.six_seed_play.project_eval"):
            monkeypatch.setattr(path, lambda r, **kwargs: project_eval(r))
        monkeypatch.setattr("jaxborg.mlflow_setup.attach_eval_metrics", lambda *a, **k: pytest.fail("MLflow write"))
        output = tmp_path / "six-seed" / f"{suite}.jsonl"
        return dict(blue=blue, reds=reds, recipe=recipe, suite=suite, output=output, context=context), calls

    return prepare


def _rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize(
    "recipe,suite,red,count",
    [
        ("cotraining_ippo_unaligned", "cross_seed_play", "cotraining_ippo_unaligned", 7),
        ("blue_ippo_unaligned_pbt_even", "non_pbt_red", "cotraining_ippo_unaligned", 7),
        (
            "cotraining_ippo_unaligned_pbt_5050_even",
            "diverse_non_pbt_red",
            "cotraining_ippo_env_diversity_unaligned",
            9,
        ),
    ],
)
def test_export_all_checkpoints_and_resume(setup_play, recipe, suite, red, count):
    args, calls = setup_play(recipe, suite, red)
    output = args["output"]
    play.run_play(**args, dry_run=True)
    assert not output.parent.exists() and not calls
    assert play.run_play(**args) == output
    assert list(output.parent.iterdir()) == [output]
    rows = _rows(output)
    summaries = [row for row in rows if row["eval_name"] == f"{suite}_summary"]
    assert len(calls) == count * 5 == len(set(calls))
    assert len(summaries) == count
    assert summaries[-1]["blue_step"] == 69_984_000
    assert all(row["red_train_seeds"] == [100, 200, 300, 400, 500] for row in summaries)
    assert all(row["mean_reward"] == -300 and row["worst_reward"] == -500 for row in summaries)
    calls.clear()
    play.run_play(**args)
    assert not calls
    args["reds"][300].write_text("replacement")
    play.run_play(**args)
    assert [seed for _, seed in calls] == [300] * count


def test_reuse_only_valid_old_matchups_and_resume_interrupted_export(setup_play, monkeypatch):
    name = "cotraining_ippo_unaligned"
    args, calls = setup_play(name, "cross_seed_play", name)
    output = play.run_play(**args)
    legacy = args["blue"].parents[2] / "eval" / f"{args['blue'].stem}_cross_seed_20260101.jsonl"
    legacy.parent.mkdir()
    rows = [row for row in _rows(output) if row.get("red_train_seed") in (100, 200)]
    for row in rows:
        row["opponent_provenance"] = None
        row["blue_checkpoint"] = "/moved"
    rows[0]["episode_role_map_ids"] = ["wrong"]
    rows[1]["policies"]["red"]["bundle_provenance"]["train_run_id"] = "stale"
    rows[2]["per_episode_seeds"] = [999]
    rows[3]["per_episode_blue_returns"] = []
    rows[4]["episode_topology_fingerprints"] = ["wrong"]
    legacy.write_text("".join(json.dumps(row) + "\n" for row in rows))
    original = legacy.read_bytes()
    output.unlink()
    calls.clear()

    evaluate = play.evaluate_matchup

    def interrupt(*args, **kwargs):
        if len(calls) == 8:
            raise InterruptedError
        return evaluate(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(play, "evaluate_matchup", interrupt)
        with pytest.raises(InterruptedError):
            play.run_play(**args)
    assert not output.exists()
    play.run_play(**args)
    assert len(set(calls)) == len(calls) == 7 * 3 + 5
    assert legacy.read_bytes() == original
    assert len(_rows(output)) == 7 * 6
    assert list(output.parent.iterdir()) == [output]


def test_refuse_incomplete_history_or_pool(setup_play):
    name = "cotraining_ippo_unaligned"
    args, calls = setup_play(name, "cross_seed_play", name)
    next(args["blue"].parent.glob("checkpoint_*.safetensors")).unlink()
    with pytest.raises(ValueError, match="all 7 checkpoints"):
        play.run_play(**args)
    args["reds"].pop(200)
    with pytest.raises(ValueError, match="five distinct"):
        play.run_play(**args)
    assert not calls
