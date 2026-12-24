import json
from types import SimpleNamespace

import pytest

from jaxborg.evaluation import env_diversity, matchup_runner, six_seed_diversity
from jaxborg.recipe import load, project_eval
from tests.cotraining.test_env_diversity_evaluation import fake_result, write_model


@pytest.fixture
def comparison(tmp_path, monkeypatch, request):
    step = getattr(request, "param", None)
    suffix = "_pbt_5050_even" if step else ""
    fixed = load(f"cotraining_mappo_unaligned{suffix}")
    diverse = load(f"cotraining_mappo_env_diversity_unaligned{suffix}")
    seeds = (42, 100, 200, 300, 400, 500)
    for recipe in (fixed, diverse):
        recipe["eval"]["topology_generation"]["count"] = 1
    for seed in seeds:
        for recipe in (fixed, diverse):
            write_model(tmp_path, recipe, seed, checkpoint_step=step)
    for module in (env_diversity, six_seed_diversity):
        monkeypatch.setattr(module, "project_eval", lambda recipe, **kwargs: project_eval(recipe))
    monkeypatch.setattr(
        six_seed_diversity,
        "build_evaluation_cases",
        lambda bank, seeds, count: [
            SimpleNamespace(episode_seed=seed, topology_fingerprint="same-topology", role_map_id="same-roles")
            for seed in seeds
        ],
    )
    return dict(
        fixed=fixed, diverse=diverse, root=tmp_path, seeds=seeds, output_dir=tmp_path / "combined", checkpoint_step=step
    )


def previous_results(comparison, new=False):
    root = comparison["root"]
    fixed, diverse, step = comparison["fixed"], comparison["diverse"], comparison["checkpoint_step"]
    seeds = comparison["seeds"][3:] if new else comparison["seeds"][:3]
    plan = env_diversity.build_plan(fixed, diverse, root, train_seeds=seeds, checkpoint_step=step)
    parent = root / "eval/seeds-300-400-500" if new else root / "eval"
    path = parent / (f"env_diversity_{diverse['meta']['name']}" + (f"_{step}" if step else ""))
    env_diversity.run_comparison(plan, path, evaluate_fn=lambda *a, **kw: fake_result(plan, {}, -1.0))
    return path


@pytest.mark.parametrize("comparison", [None, 7_776_000], indirect=True)
def test_reuse_each_trio_complete_cross_group_pairs_and_resume(comparison, monkeypatch):
    sources = [previous_results(comparison, new) for new in (False, True)]
    originals = {f: f.read_bytes() for source in sources for f in source.iterdir()}
    output = comparison["output_dir"]
    plan = six_seed_diversity.run_diversity(**comparison, dry_run=True)
    assert not output.exists()
    assert len(plan["matchups"]) == 120
    assert all(m["blue_seed"] != m["red_seed"] for m in plan["matchups"])
    assert {m["steps"] for m in plan["models"]} == {comparison["checkpoint_step"] or 69_984_000}
    calls = []
    context = object()

    def evaluate(blue, red, **kwargs):
        assert kwargs["context"] is context
        calls.append((blue, red))
        return fake_result(plan, {}, -2.0)

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", evaluate)
    summary = six_seed_diversity.run_diversity(**comparison, context=context)
    assert len(set(calls)) == len(calls) == 72
    assert len(summary["paired_matchups"]) == 60
    assert summary["overall"]["metrics"]["reward"]["baseline"] == pytest.approx(-1.6)
    reused = json.loads((output / "baseline_42_vs_diverse_100.json").read_text())
    assert "reused_from" in reused
    assert six_seed_diversity.run_diversity(**comparison, context=context) == summary
    assert len(calls) == 72
    assert all(path.read_bytes() == data for path, data in originals.items())


def test_stale_source_checkpoints_cases_and_results_are_recomputed(comparison, monkeypatch):
    source = previous_results(comparison)
    manifest = source / "manifest.json"
    saved = json.loads(manifest.read_text())
    saved["models"][0]["sha256"] = "stale"
    manifest.write_text(json.dumps(saved))
    cell = source / "diverse_100_vs_baseline_200.json"
    stale = json.loads(cell.read_text())
    stale["episode_role_map_ids"][0] = "wrong roles"
    cell.write_text(json.dumps(stale))
    (source / "baseline_100_vs_diverse_200.json").write_text("{")
    plan = six_seed_diversity.run_diversity(**comparison, dry_run=True)
    calls = []

    def evaluate(blue, red, **kwargs):
        calls.append((blue, red))
        return fake_result(plan, {}, -2.0)

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", evaluate)
    six_seed_diversity.run_diversity(**comparison)
    # Eight cells involve the stale model. Another two are unusable.
    assert len(calls) == 120 - 24 + 8 + 2


def test_missing_seed_and_writing_into_source_are_rejected(comparison):
    directory = comparison["root"] / "eval" / "env_diversity_cotraining_mappo_env_diversity_unaligned"
    with pytest.raises(ValueError, match="separate output"):
        six_seed_diversity.run_diversity(**{**comparison, "output_dir": directory})
    comparison["seeds"] = (*comparison["seeds"][:-1], 600)
    with pytest.raises(ValueError, match="lack models.*600"):
        six_seed_diversity.run_diversity(**comparison, dry_run=True)
