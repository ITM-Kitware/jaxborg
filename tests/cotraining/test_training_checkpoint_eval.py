from __future__ import annotations

import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from jaxborg.evaluation.training_checkpoint import (
    TrainingCheckpointEvaluation,
    evaluate_training_checkpoint,
)


def _recipe(*, teams: str = "blue", eval_name: str = "cia_c") -> dict:
    return {
        "meta": {"name": "checkpoint-eval-test"},
        "algorithm": "ippo",
        "core": {"lr": 3e-4, "gamma": 0.99, "gae_lambda": 0.95},
        "arch": {"name": "shared", "hidden_dim": 8, "hidden_layers": 1},
        "train": {
            "teams": teams,
            "episode_length": 10,
            "buffer_size": 20,
            "total_timesteps": 100,
            "variant": "cc4_stock",
        },
        "eval": {"variant": eval_name},
    }


def test_blue_only_checkpoint_eval_uses_native_fsm_and_matching_heldout_bank(monkeypatch):
    from jaxborg.evaluation import jax_scripted_red, training_checkpoint
    from jaxborg.recipe import load

    recipe = load("blue_mappo_alignment_bonus_c")
    monkeypatch.setattr(training_checkpoint, "project_eval", lambda *a, **kw: {"TOPOLOGY_BANK": ["t100", "t101"]})
    calls = []

    def evaluate(path, **kwargs):
        calls.append(kwargs)
        return [
            {
                "mean_reward": -3.0,
                "per_episode": [-2.0, -4.0],
                "cia_summary": {"c": {"mean": -1.0}},
                "per_episode_cia": [{"c": -1.0, "i": 0.0, "a": 0.0}] * 2,
                "episode_role_map_ids": ["r100", "r101"],
                "topology_role_maps": [],
            }
        ]

    monkeypatch.setattr(jax_scripted_red, "evaluate_jax_scripted_reds", evaluate)
    result = evaluate_training_checkpoint(
        "blue.safetensors", backend="jax", recipe=recipe, seed=42, episodes_per_seed=1
    )
    assert result.mean_rewards == {"blue": -3.0}
    assert result.episode_role_map_ids == ["r100", "r101"]
    assert result.reward_scores["mean_reward_shaping"] == -1503.0
    assert calls[0]["reds"] == ("fsm",)
    assert calls[0]["topology_paths"] == ["t100", "t101"]
    assert calls[0]["seeds"] == [1000]
    assert calls[0]["episodes_per_seed"] == 1
    assert calls[0]["base_variant"].cage4_enhanced_obs
    assert calls[0]["base_variant"].blue_observation_version == 2


@pytest.mark.parametrize(
    ("backend", "expected_backend"),
    [
        ("jax", "jax"),
        ("cyborg", "cyborg"),
        ("torch", "cyborg"),
        ("cleanrl", "cyborg"),
    ],
)
def test_joint_checkpoint_eval_uses_one_bundle_and_ten_episodes(
    monkeypatch,
    backend,
    expected_backend,
):
    from jaxborg.evaluation import matchup_runner

    calls = []

    def fake_evaluate_matchup(blue_model, red_model, **kwargs):
        calls.append((blue_model, red_model, kwargs))
        return SimpleNamespace(
            blue_returns=[1.0, 3.0, 8.0],
            red_returns=[-1.0, -3.0, -8.0],
        )

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", fake_evaluate_matchup)
    recipe = _recipe(teams="both")
    recipe["mlflow"] = {
        "checkpoint_eval": {
            "seed": 777,
            "deterministic": True,
        }
    }
    checkpoint = Path("checkpoints/checkpoint_500.pt")

    rewards = evaluate_training_checkpoint(
        checkpoint,
        backend=backend,
        recipe=recipe,
        seed=12,
    )

    assert rewards.mean_rewards == {
        "blue": pytest.approx(4.0),
        "red": pytest.approx(-4.0),
    }
    assert rewards.reward_scores["mean_reward_default"] == 4.0
    assert rewards.reward_scores["per_episode_reward_shaping"] == [None, None, None]
    assert len(calls) == 1
    blue_model, red_model, kwargs = calls[0]
    assert blue_model == checkpoint
    assert red_model == checkpoint
    assert kwargs["backend"] == expected_backend
    assert kwargs["variant"].name == "cia_c"
    assert kwargs["seeds"] == [777]
    assert kwargs["episodes_per_seed"] == 10
    assert kwargs["deterministic"] is True
    assert kwargs["progress"] is False
    assert kwargs["topology_path"] is None
    assert kwargs["topology_sampling"] == "exhaustive"


def test_joint_checkpoint_eval_uses_recipe_held_out_topologies(monkeypatch, tmp_path):
    from jaxborg.evaluation import matchup_runner, training_checkpoint

    bank = (tmp_path / "eval-10.npz", tmp_path / "eval-11.npz")
    captured = {}

    monkeypatch.setattr(
        training_checkpoint,
        "project_eval",
        lambda recipe, **_kwargs: {"TOPOLOGY_BANK": bank, "TOPOLOGY_SAMPLING": "exhaustive"},
    )

    def fake_evaluate_matchup(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(blue_returns=[1.0], red_returns=[-1.0])

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", fake_evaluate_matchup)
    evaluate_training_checkpoint(
        "checkpoint.safetensors",
        backend="jax",
        recipe=_recipe(teams="both"),
        seed=3,
        episodes_per_seed=1,
    )

    assert captured["topology_path"] == bank
    assert captured["topology_sampling"] == "exhaustive"


def test_joint_checkpoint_eval_returns_structured_cia_when_enabled(monkeypatch, tmp_path):
    from jaxborg.evaluation import matchup_runner, training_checkpoint

    bank = (tmp_path / "eval.snapshot.npz",)
    cia = {"enabled": True, "metric": "resilience", "role_assignment": "fixed_per_topology"}
    captured = {}
    monkeypatch.setattr(
        training_checkpoint,
        "project_eval",
        lambda recipe, **_kwargs: {
            "TOPOLOGY_BANK": bank,
            "TOPOLOGY_SAMPLING": "exhaustive",
            "CIA": cia,
        },
    )

    def fake_evaluate_matchup(*args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            blue_returns=[3.0, 5.0],
            red_returns=[-3.0, -5.0],
            cia_summary={
                "n": 2,
                "c": {"mean": -1.0, "std": 0.0},
                "i": {"mean": 0.0, "std": 0.0},
                "a": {"mean": -1.0, "std": 0.0},
            },
            per_episode_cia=[{"c": -1.0, "i": 0.0, "a": -1.0}] * 2,
            episode_role_map_ids=["fixed"] * 2,
            topology_role_maps=[{"topology_path": str(bank[0]), "role_map_id": "fixed"}],
        )

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", fake_evaluate_matchup)
    recipe = _recipe(teams="both", eval_name="cia_resilience")
    recipe["eval"]["cia"] = cia

    result = evaluate_training_checkpoint(
        "checkpoint.safetensors",
        backend="jax",
        recipe=recipe,
        seed=3,
        episodes_per_seed=2,
    )

    assert isinstance(result, TrainingCheckpointEvaluation)
    assert result.mean_rewards == {"blue": 4.0, "red": -4.0}
    assert result.episode_role_map_ids == ["fixed", "fixed"]
    assert captured["cia"] == cia


@pytest.mark.parametrize(
    ("teams", "expected"),
    [
        ("blue", {"blue": pytest.approx(4.0)}),
        ("red", {"red": pytest.approx(-4.0)}),
    ],
)
def test_learned_matchup_returns_only_trained_team(monkeypatch, teams, expected):
    from jaxborg.evaluation import matchup_runner

    monkeypatch.setattr(
        matchup_runner,
        "evaluate_matchup",
        lambda *_args, **_kwargs: SimpleNamespace(
            blue_returns=[1.0, 7.0],
            red_returns=[-1.0, -7.0],
        ),
    )
    recipe = _recipe(teams=teams)
    if teams == "blue":
        recipe["train"]["opponents"] = {"red": "frozen-red.safetensors"}

    assert (
        evaluate_training_checkpoint(
            "checkpoint.safetensors",
            backend="jax",
            recipe=recipe,
            seed=1,
        ).mean_rewards
        == expected
    )


def test_legacy_jax_checkpoint_eval_dispatches_to_cyborg_contract(monkeypatch):
    from jaxborg.evaluation import jax_runner

    calls = []

    def fake_evaluate(checkpoint, **kwargs):
        calls.append((checkpoint, kwargs))
        return [2.0, 4.0, 9.0], [100_005, 100_006, 100_007], {"meta": {"name": "ignored"}}

    monkeypatch.setattr(jax_runner, "evaluate_jax_on_cyborg", fake_evaluate)
    checkpoint = Path("checkpoint_250.safetensors")

    rewards = evaluate_training_checkpoint(
        checkpoint,
        backend="jax",
        recipe=_recipe(eval_name="cia_i"),
        seed=5,
    )

    assert rewards.mean_rewards == {"blue": pytest.approx(5.0)}
    assert len(calls) == 1
    called_checkpoint, kwargs = calls[0]
    assert called_checkpoint == checkpoint
    assert kwargs["variant"].name == "cia_i"
    assert kwargs["seeds"] == [100_005]
    assert kwargs["episodes_per_seed"] == 10
    assert kwargs["deterministic"] is False
    assert kwargs["workers"] == 1
    assert kwargs["progress"] is False


def test_legacy_cyborg_checkpoint_eval_dispatches_to_cyborg_runner(monkeypatch):
    from jaxborg.evaluation import cyborg_runner

    calls = []

    def fake_evaluate(checkpoint, **kwargs):
        calls.append((checkpoint, kwargs))
        return [-6.0, -2.0], [100_009, 100_010]

    monkeypatch.setattr(cyborg_runner, "evaluate_on_cyborg", fake_evaluate)
    checkpoint = Path("checkpoint_250.pt")

    rewards = evaluate_training_checkpoint(
        checkpoint,
        backend="cleanrl",
        recipe=_recipe(eval_name="cia_a"),
        seed=9,
    )

    assert rewards.mean_rewards == {"blue": pytest.approx(-4.0)}
    assert len(calls) == 1
    called_checkpoint, kwargs = calls[0]
    assert called_checkpoint == checkpoint
    assert kwargs["variant"].name == "cia_a"
    assert kwargs["seeds"] == [100_009]
    assert kwargs["episodes_per_seed"] == 10
    assert kwargs["deterministic"] is False
    assert kwargs["workers"] == 1
    assert kwargs["progress"] is False


@pytest.mark.parametrize("episodes_per_seed", [0, -1])
def test_checkpoint_eval_rejects_non_positive_episode_count(episodes_per_seed):
    with pytest.raises(ValueError, match="episodes_per_seed must be positive"):
        evaluate_training_checkpoint(
            "checkpoint.safetensors",
            backend="jax",
            recipe=_recipe(),
            seed=1,
            episodes_per_seed=episodes_per_seed,
        )


def test_checkpoint_eval_accepts_legacy_episodes_keyword(monkeypatch):
    from jaxborg.evaluation import matchup_runner

    captured = {}

    def fake_evaluate(*_args, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(blue_returns=[1.0], red_returns=[-1.0])

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", fake_evaluate)
    evaluate_training_checkpoint(
        "checkpoint.safetensors",
        backend="jax",
        recipe=_recipe(teams="both"),
        seed=1,
        episodes=2,
    )

    assert captured["episodes_per_seed"] == 2


def test_checkpoint_eval_rejects_unknown_backend():
    with pytest.raises(ValueError, match="backend must be 'jax' or 'cyborg'"):
        evaluate_training_checkpoint(
            "checkpoint.bin",
            backend="unknown",
            recipe=_recipe(),
            seed=1,
        )


def test_cyborg_checkpoint_eval_restores_python_numpy_and_torch_rng(monkeypatch):
    import torch

    from jaxborg.evaluation import matchup_runner

    def fake_evaluate(*_args, **_kwargs):
        random.seed(901)
        np.random.seed(902)
        torch.manual_seed(903)
        random.random()
        np.random.random()
        torch.rand(1)
        return SimpleNamespace(blue_returns=[1.0], red_returns=[-1.0])

    monkeypatch.setattr(matchup_runner, "evaluate_matchup", fake_evaluate)
    original_python = random.getstate()
    original_numpy = np.random.get_state()
    original_torch = torch.random.get_rng_state()
    try:
        random.seed(101)
        np.random.seed(102)
        torch.manual_seed(103)
        expected_python = random.getstate()
        expected_numpy = np.random.get_state()
        expected_torch = torch.random.get_rng_state().clone()

        evaluate_training_checkpoint(
            "checkpoint.pt",
            backend="torch",
            recipe=_recipe(teams="both"),
            seed=1,
        )

        assert random.getstate() == expected_python
        actual_numpy = np.random.get_state()
        assert actual_numpy[0] == expected_numpy[0]
        np.testing.assert_array_equal(actual_numpy[1], expected_numpy[1])
        assert actual_numpy[2:] == expected_numpy[2:]
        torch.testing.assert_close(torch.random.get_rng_state(), expected_torch)
    finally:
        random.setstate(original_python)
        np.random.set_state(original_numpy)
        torch.random.set_rng_state(original_torch)


@pytest.mark.parametrize("backend", ["jax", "cyborg"])
def test_omitted_reward_still_requests_paired_checkpoint_scores(monkeypatch, backend):
    from jaxborg.evaluation import cyborg_runner, jax_runner
    from jaxborg.evaluation.reward_reporting import reward_fields

    recipe = _recipe()

    def evaluate(*args, reward_report, **kwargs):
        reward_report.update(reward_fields([-2.0], [{"c": -1, "i": 0, "a": 0}], steps=10, recipe=recipe))
        result = ([-2.0], [1])
        return (*result, recipe) if backend == "jax" else result

    module = jax_runner if backend == "jax" else cyborg_runner
    function = "evaluate_jax_on_cyborg" if backend == "jax" else "evaluate_on_cyborg"
    monkeypatch.setattr(module, function, evaluate)
    result = evaluate_training_checkpoint("model", backend=backend, recipe=recipe, seed=1)
    assert result.mean_rewards == {"blue": -2.0}
    assert result.reward_scores["mean_reward_shaping"] == -12.0
    assert result.reward_scores["reward_config"]["name"] == "default"
