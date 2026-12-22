from copy import deepcopy

import jax
import numpy as np
import pytest
import yaml

from jaxborg.opponent_population import OpponentPopulationSettings
from jaxborg.recipe import load, project_cleanrl, project_team_configs
from jaxborg.training_resume import LATEST_CHECKPOINT, save_training_checkpoint, select_training_resume


def population_config(preserve=False, learned=75):
    return {
        "enabled": True,
        "preserve_red_batch_size": preserve,
        "blue": [{"opponent": "cotrained", "percentage": learned}, {"opponent": "fsm", "percentage": 100 - learned}],
    }


def test_population_sampling_is_seeded_and_respects_percentages():
    settings = OpponentPopulationSettings.from_config(population_config())
    keys = jax.random.split(jax.random.PRNGKey(13), 10000)
    first = jax.jit(jax.vmap(settings.sample))(keys)
    np.testing.assert_array_equal(first, jax.vmap(settings.sample)(keys))
    assert set(np.asarray(first)) == {0, 1}
    assert np.mean(np.asarray(first) == 0) == pytest.approx(0.75, abs=0.02)
    for percentage, expected in ((0, 1), (100, 0)):
        settings = OpponentPopulationSettings.from_config(population_config(learned=percentage))
        np.testing.assert_array_equal(jax.vmap(settings.sample)(keys[:100]), expected)


@pytest.mark.parametrize("learned,extra", [(0, 96), (25, 72), (50, 48), (75, 24), (100, 0)])
def test_preserved_population_supplements_only_the_learned_shortfall(learned, extra):
    settings = OpponentPopulationSettings.from_config(population_config(preserve=True, learned=learned))
    assert settings.primary_learned_envs(96) == 96 - extra
    assert settings.supplemental_envs(96) == extra
    assert OpponentPopulationSettings.from_config(population_config(learned=learned)).supplemental_envs(96) == 0


def test_preserved_population_rejects_fractional_quota_without_rounding():
    settings = OpponentPopulationSettings.from_config(population_config(preserve=True, learned=50))
    with pytest.raises(ValueError, match="integer"):
        settings.supplemental_envs(3)


def test_conditional_scripted_sampling_retains_relative_weights():
    settings = OpponentPopulationSettings((50, 10, 40, 0, 0), True)
    samples = np.asarray(jax.jit(jax.vmap(settings.sample_scripted))(jax.random.split(jax.random.PRNGKey(9), 10000)))
    assert set(samples) == {1, 2}
    assert np.mean(samples == 1) == pytest.approx(0.2, abs=0.02)


@pytest.mark.parametrize(
    "raw",
    [
        [],
        True,
        {"enabled": "true"},
        {"red": []},
        {"blue": []},
        {"blue": "fsm"},
        {"preserve_red_batch_size": 1},
        {"other": True},
        {"blue": [{"opponent": "unknown", "percentage": 100}]},
        {"blue": [{"opponent": [], "percentage": 100}]},
        {"blue": [{"opponent": "fsm", "percentage": 50}, {"opponent": "fsm", "percentage": 50}]},
        {"blue": [{"opponent": "fsm", "percentage": 99}]},
        {"blue": [{"opponent": "fsm", "percentage": -1}]},
        {"blue": [{"opponent": "fsm", "percentage": float("nan")}]},
        {"blue": [{"opponent": "fsm", "percentage": float("inf")}]},
        {"blue": [{"opponent": "fsm", "percentage": True}]},
        {"blue": [{"opponent": "fsm", "percentage": "100"}]},
        {"blue": [{"opponent": "fsm", "percentage": 100, "extra": True}]},
    ],
)
def test_invalid_population_settings_are_rejected(raw):
    with pytest.raises(ValueError, match="opponent_population"):
        OpponentPopulationSettings.from_config(raw)


def test_disabled_population_and_missing_population_are_legacy():
    assert OpponentPopulationSettings.from_config(None) is None
    assert OpponentPopulationSettings.from_config({"enabled": False}) is None
    assert OpponentPopulationSettings.from_config({**population_config(), "enabled": False}) is None


def test_population_requires_joint_jax_training(tmp_path, monkeypatch):
    monkeypatch.setattr("jaxborg.recipe._resolve_topology_bank", lambda *_args, **_kwargs: ())
    recipe = load("cotraining")
    recipe["train"]["opponent_population"] = population_config()
    with pytest.raises(ValueError, match="opponent_population.*JAX joint"):
        project_cleanrl(recipe)
    recipe["train"]["teams"] = "blue"
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="opponent_population requires train.teams: both"):
        load(str(path))


@pytest.mark.parametrize(
    "base",
    [
        "cotraining",
        "cotraining_lstm",
        "cotraining_mappo",
        "cotraining_env_diversity",
        "cotraining_lstm_env_diversity",
        "cotraining_mappo_env_diversity",
    ],
)
@pytest.mark.parametrize("split,learned", [("5050", 50), ("7525", 75)])
def test_population_recipe_splits_preserve_training_settings(base, split, learned, monkeypatch):
    monkeypatch.setattr("jaxborg.recipe._resolve_topology_bank", lambda *_args, **_kwargs: ())
    suffix = "pbt" if "mappo" in base else "pbt_adaptive_updates"
    recipe = load(f"{base}_{suffix}_{split}")
    assert recipe["meta"]["name"] == f"{base}_{suffix}_{split}"
    settings = recipe["train"]["opponent_population"]
    assert settings == population_config(learned=learned)
    configs = project_team_configs(recipe, "jax")
    assert configs["blue"]["OPPONENT_POPULATION"] == configs["red"]["OPPONENT_POPULATION"] == settings
    assert configs["blue"]["OPPONENT_POPULATION"] is not settings
    if "lstm" in base or "mappo" in base:
        assert all(cfg["ADAPTIVE_UPDATES"] is None and cfg["UPDATE_EVERY"] == 1 for cfg in configs.values())
    else:
        source = project_team_configs(load(f"{base}_adaptive_updates_separate"), "jax")
        for team in ("blue", "red"):
            for key in ("ADAPTIVE_UPDATES", "UPDATE_EVERY", "LR", "ANNEAL_LR"):
                assert configs[team][key] == source[team][key]
    if base.endswith("_env_diversity"):
        control = f"{base.removesuffix('_env_diversity')}_{suffix}_{split}"
        assert recipe["eval"]["env_diversity"]["baseline_recipe"] == control
        assert load(control)["train"]["topology_generation"]["count"] == 1
    for suite in ("play_priors", "checkpoint_scripted_reds"):
        assert recipe["eval"][suite]["enabled"] is True

    other_split = "7525" if split == "5050" else "5050"
    other = load(f"{base}_{suffix}_{other_split}")
    for item in (recipe, other):
        del item["train"]["opponent_population"]
    # The splits have independently selected evaluation suites, while their
    # training settings differ only in opponent percentages.
    for section in ("algorithm", "cage4_enhanced_obs", "core", "arch", "train", "jax"):
        assert recipe[section] == other[section]


def test_every_scripted_type_is_supported_without_altering_percentages():
    config = deepcopy(population_config())
    config["blue"] = [{"opponent": name, "percentage": 25} for name in ("fsm", "cia_c", "cia_i", "cia_a")]
    assert OpponentPopulationSettings.from_config(config).percentages == (0, 25, 25, 25, 25, 0, 0, 0)


def test_hmarl_and_cia_scripted_mix_has_no_learned_red_and_equal_alternatives():
    settings = OpponentPopulationSettings.from_config(
        load("blue_lstm_unaligned_pbt_5050")["train"]["opponent_population"]
    )
    assert settings.percentages[0] == 0
    assert settings.percentages[1] == 50
    assert settings.percentages[2:] == pytest.approx((50 / 6,) * 6)
    samples = np.asarray(jax.jit(jax.vmap(settings.sample))(jax.random.split(jax.random.PRNGKey(9), 12000)))
    assert set(samples) == set(range(1, 8))
    assert np.mean(samples == 1) == pytest.approx(0.5, abs=0.02)
    for opponent_id in range(2, 8):
        assert np.mean(samples == opponent_id) == pytest.approx(1 / 12, abs=0.015)


@pytest.mark.parametrize("family", ["ippo", "mappo"])
@pytest.mark.parametrize("diversity,count", [("", 1), ("_env_diversity", 100)])
def test_unaligned_cotraining_5050_preserves_red_batch_and_evaluates_all_opponents(family, diversity, count):
    recipe = load(f"cotraining_{family}{diversity}_unaligned_pbt_5050_even")
    train = recipe["train"]
    assert train["teams"] == "both"
    assert train["topology_generation"]["count"] == count
    if diversity:
        assert recipe["eval"]["env_diversity"]["baseline_recipe"] == f"cotraining_{family}_unaligned_pbt_5050_even"
    assert train["total_timesteps"] == 70_000_000
    settings = OpponentPopulationSettings.from_config(train["opponent_population"])
    assert settings.percentages == pytest.approx((50,) + (50 / 7,) * 7)
    num_envs = recipe["jax"]["num_envs"]
    assert settings.preserve_red_batch_size
    assert settings.primary_learned_envs(num_envs) == settings.supplemental_envs(num_envs) == 48

    suite = recipe["eval"]["checkpoint_scripted_reds"]
    assert suite["enabled"] and suite["required"] and suite["include_final"]
    assert set(suite["reds"]) == {"fsm", "cia_c", "cia_i", "cia_a", "aggressive", "stealthy", "impact"}
    rollout_steps = num_envs * train["episode_length"]
    stride = rollout_steps * recipe["jax"]["checkpoint_every_updates"]
    assert suite["every_steps"] == recipe["mlflow"]["checkpoint_eval"]["every_steps"] == stride
    final_step = train["total_timesteps"] // rollout_steps * rollout_steps
    assert final_step == 69_984_000 == 9 * stride
    for name in ("cross_seed_play", "play_priors", "cross_play"):
        assert recipe["eval"][name]["max_checkpoints"] == 9


@pytest.mark.parametrize("family", ["ippo", "mappo"])
@pytest.mark.parametrize("diversity", ["", "_env_diversity"])
def test_unaligned_cotraining_5050_can_extend_budget(tmp_path, family, diversity):
    recipe = load(f"cotraining_{family}{diversity}_unaligned_pbt_5050_even")
    rollout_steps = recipe["jax"]["num_envs"] * recipe["train"]["episode_length"]
    completed = recipe["train"]["total_timesteps"] // rollout_steps
    save_training_checkpoint(
        tmp_path / LATEST_CHECKPOINT,
        recipe=recipe,
        seed=42,
        completed_updates=completed,
        rollout_steps=rollout_steps,
        state={"update": completed},
    )
    extended = deepcopy(recipe)
    extended["train"]["total_timesteps"] = 100_000_000
    checkpoint = select_training_resume(
        tmp_path,
        extended,
        seed=42,
        rollout_steps=rollout_steps,
        total_updates=extended["train"]["total_timesteps"] // rollout_steps,
        requested="latest",
    )
    assert checkpoint.completed_updates == checkpoint.state["update"] == 1458


@pytest.mark.parametrize("family", ["mappo", "ippo"])
@pytest.mark.parametrize("diversity,count", [("", 1), ("_env_diversity", 100)])
def test_blue_even_population_matches_5050_controls(family, diversity, count):
    name = f"blue_{family}{diversity}_unaligned_pbt_even"
    recipe = load(name)
    assert recipe["meta"]["name"] == name
    assert recipe["train"]["teams"] == "blue"
    assert recipe["train"]["topology_generation"]["count"] == count
    settings = OpponentPopulationSettings.from_config(recipe["train"]["opponent_population"])
    assert settings.percentages == pytest.approx((0,) + (100 / 7,) * 7)

    # Every training opponent also faces Blue at each saved checkpoint.
    opponents = [entry["opponent"] for entry in recipe["train"]["opponent_population"]["blue"]]
    assert sorted(recipe["eval"]["checkpoint_scripted_reds"]["reds"]) == sorted(opponents)

    # Feedforward IPPO has a 50/50 control only for the single training topology.
    control = load(f"blue_{family}_unaligned_pbt_5050")
    control["train"]["topology_generation"]["count"] = count
    control["eval"]["checkpoint_scripted_reds"]["reds"].extend(["aggressive", "stealthy", "impact"])
    for entry in control["train"]["opponent_population"]["blue"]:
        entry["percentage"] = 100 / 7
    for key in ("algorithm", "cage4_enhanced_obs", "core", "arch", "train", "jax", "mlflow", "eval"):
        assert recipe[key] == control[key]
