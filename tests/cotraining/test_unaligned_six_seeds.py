"""Check the six-seed evaluation plan and model identities without Slurm or GPUs."""

import pytest

from jaxborg.recipe import load
from scripts.eval import eval_unaligned_six_seeds as sweep
from tests.cotraining.test_env_diversity_evaluation import write_model

NEW = (300, 400, 500)


def test_preview_reports_original_models_needed_before_evaluation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("JAXBORG_SEEDS", "300 400 500")
    name = "cotraining_ippo_unaligned"
    args = ["--experiment", name, str(tmp_path)]
    sweep.main([*args, "--dry-run"])
    preview = capsys.readouterr().out
    assert "3 original, 3 new" in preview
    assert f"{name} seeds [42, 100, 200]" in preview
    with pytest.raises(SystemExit) as error:
        sweep.main([*args, "--check"])
    assert error.value.code == 2
    assert "Missing final models" in capsys.readouterr().err


def test_preflight_detects_wrong_checkpoint_identity(tmp_path):
    recipe = load("cotraining_mappo_unaligned")
    model = write_model(tmp_path, recipe, 42)
    for step in sweep.steps(recipe)[:-1]:
        write_model(tmp_path, recipe, 42, checkpoint_step=step)
    sweep.check_model(model, recipe, 42)
    write_model(tmp_path, recipe, 42, checkpoint_step=10_032_000, provenance_override={"seed": 300})
    with pytest.raises(ValueError, match="provenance"):
        sweep.check_model(model, recipe, 42)


def test_workers_cover_both_directions_and_use_matching_controls(tmp_path, monkeypatch):
    from jaxborg.evaluation import six_seed_diversity, six_seed_play

    name = "cotraining_ippo_unaligned"
    blue = "blue_ippo_unaligned_pbt_5050"
    diverse = "cotraining_ippo_env_diversity_unaligned"
    recipes = {n: load(n) for n in (name, blue, diverse)}
    directories = {n: tmp_path / ("blue" if n == blue else "co") for n in recipes}
    models = {n: {s: d / f"{n}_{s}" for s in sweep.ORIGINAL + NEW} for n, d in directories.items()}
    curves, paired = [], []
    monkeypatch.setattr(six_seed_play, "run_play", lambda **kw: curves.append(kw))
    monkeypatch.setattr(six_seed_diversity, "run_diversity", lambda **kw: paired.append(kw))
    tasks = sweep.plan(recipes, sweep.ORIGINAL + NEW)
    for gpu in range(3):
        sweep.run_worker(gpu, recipes, models, directories, *tasks)
    assert len(paired) == 1 and paired[0]["root"] == directories[diverse]
    assert paired[0]["seeds"] == sweep.ORIGINAL + NEW
    assert paired[0]["output_dir"].parent == directories[diverse] / "eval/six_seeds"
    assert len(curves) == len({c["output"] for c in curves}) == 18
    for c in curves:
        tag, seed = c["blue"].name.rsplit("_", 1)
        assert c["output"].parent == directories[tag] / "eval/six_seeds"
        red = name if tag == blue else tag
        assert c["reds"] == {s: path for s, path in models[red].items() if s != int(seed)}
