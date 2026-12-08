from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxborg.alignment_config import alignment_settings
from jaxborg.blue_observation_contract import recipe_blue_obs_size
from jaxborg.blue_only_env import BlueOnlyCC4Env
from jaxborg.policies import init_policy_params, initial_carry, policy_from_arch, policy_step
from jaxborg.recipe import load, project_cleanrl, project_jax, team_recipe, train_variant
from jaxborg.scenarios.cc4.topology import build_topology, save_topology


def test_complete_blue_only_matrix_matches_cotraining(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxborg.recipe._resolve_topology_bank", lambda *a, **kw: ())
    paths = sorted(
        path
        for directory in ("bonus", "constrained")
        for path in (Path("recipes/blue_only/alignment") / directory).glob("*.yaml")
    )
    assert len(paths) == 36
    counts = {"bonus": 0, "constraint": 0}
    for path in paths:
        recipe = load(str(path))
        source = load(recipe["meta"]["source"])
        train = recipe["train"]
        mode = train["alignment_reward_type"]
        counts[mode] += 1
        assert train["teams"] == "blue" and train["scripted_red"] == "fsm"
        assert not train.get("opponents") and not train.get("opponent_population")
        assert not train.get("adaptive_updates")
        assert recipe_blue_obs_size(recipe) == recipe_blue_obs_size(source) == 450
        assert team_recipe(recipe, "blue")["arch"] == team_recipe(source, "blue")["arch"]
        assert team_recipe(recipe, "blue")["core"] == team_recipe(source, "blue")["core"]
        assert train_variant(recipe) == train_variant(source)
        assert recipe["jax"] == source["jax"]
        for key in ("episode_length", "total_timesteps", "topology_generation", "reward"):
            assert train[key] == source["train"][key]
        for key in ("cia", "topology_generation", "topology_sampling", "checkpoint_scripted_reds"):
            assert recipe["eval"][key] == source["eval"][key]
        assert [s["name"] for s in recipe["eval"]["after_training"]] == [
            "cage4-benchmark",
            "scripted-reds",
            "hmarl-reds",
        ]
        if mode == "constraint":
            # Each experiment uses its own matching baseline/opponent family.
            baseline_keys = {"reference_manifest", "calibration_topology_count", "reference_opponent"}
            if path.stem.endswith("_adaptive_c"):
                # The Blue-only C sweep uses a tighter operational reward floor.
                baseline_keys.add("delta")
                assert alignment_settings(recipe).delta == 25.0
            assert {k: v for k, v in train["alignment_constraint"].items() if k not in baseline_keys} == {
                k: v for k, v in source["train"]["alignment_constraint"].items() if k not in baseline_keys
            }
            assert alignment_settings(source).reference_opponent == "learned"
            assert alignment_settings(recipe).reference_envs(96) == 24
            assert alignment_settings(recipe).reference_opponent == "fsm"
            with pytest.raises(ValueError, match="Calibrate R0"):
                project_jax(recipe)
            train["alignment_constraint"]["reference_manifest"] = str(tmp_path / "calibrated.yaml")
        assert project_jax(recipe)["SCRIPTED_RED"] == "fsm"
        with pytest.raises(ValueError, match="JAX joint"):
            project_cleanrl(recipe)
    assert counts == {"bonus": 12, "constraint": 24}


def test_unaligned_controls_preserve_blue_training_and_disable_alignment(monkeypatch):
    from jaxborg.evaluation.reward_reporting import reward_fields
    from jaxborg.reward_config import RewardConfig

    monkeypatch.setattr("jaxborg.recipe._resolve_topology_bank", lambda *a, **kw: ())
    paths = sorted(Path("recipes/blue_only/alignment/unaligned").glob("*.yaml"))
    assert len(paths) == 6
    assert {p.stem for p in paths} == {
        f"blue_{model}{diversity}_unaligned"
        for model in ("mappo", "lstm", "ippo")
        for diversity in ("", "_env_diversity")
    }
    for path in paths:
        recipe = load(str(path))
        source = load(recipe["meta"]["source"])
        for key in ("algorithm", "core", "jax", "eval", "mlflow"):
            assert recipe[key] == source[key]
        expected_arch = (
            dict(name="shared", hidden_dim=256, hidden_layers=2, activation="tanh")
            if path.stem.startswith("blue_ippo_")
            else source["arch"]
        )
        assert recipe["arch"] == expected_arch
        assert {k: v for k, v in recipe["train"].items() if k != "reward"} == {
            k: v for k, v in source["train"].items() if k != "reward"
        }
        assert recipe["train"]["teams"] == "blue"
        assert recipe["train"]["scripted_red"] == "fsm"
        assert recipe_blue_obs_size(recipe) == 450
        assert alignment_settings(recipe) is None
        config = project_jax(recipe)
        assert config["ALIGNMENT_CONSTRAINT"] is None
        assert config["REWARD_CONFIG"] == RewardConfig("default", 0.0, (0.0, 0.0, 0.0))
        # With nonzero CIA scores, neither the training selector nor paired
        # evaluation reporting introduces an alignment bonus for the control.
        scores = reward_fields([-7.0], [{"c": -1.0, "i": -2.0, "a": -3.0}], steps=500, recipe=recipe)
        assert scores["per_episode_reward_shaping"] == scores["per_episode_reward_default"] == [-7.0]


@pytest.mark.parametrize("architecture", ["lstm", "mappo"])
@pytest.mark.parametrize("topologies", [1, 2])
def test_native_blue_only_450_observations_and_policy_inputs(tmp_path, architecture, topologies):
    recipe = load(f"blue_{architecture}_alignment_bonus_c")
    variant = train_variant(recipe)
    paths = []
    for seed in range(topologies):
        path = tmp_path / f"topology{seed}.npz"
        save_topology(build_topology(jax.random.PRNGKey(seed), training_mode=True, op_zone_min_servers=3), path)
        paths.append(path)
    env = BlueOnlyCC4Env(variant, topology_path=paths, training_mode=True, reference_envs=1)
    obs, state = env.reset_batch(jax.random.split(jax.random.PRNGKey(10), 2), jax.random.PRNGKey(11))
    np.testing.assert_array_equal(state.opponent_id, [1, 0])
    np.testing.assert_array_equal(state.state.host_resilience_role, state.extras["host_resilience_role"])
    assert obs["blue_0"].shape == (2, 450)
    assert env.observation_space("blue_0").shape == (450,)
    masks = jax.vmap(env.get_avail_actions)(state)
    network = policy_from_arch(
        {**team_recipe(recipe, "blue")["arch"], "hidden_dim": 4}, action_dim=env.action_space("blue_0").n
    )
    params = init_policy_params(network, jax.random.PRNGKey(12), 450)
    critic = (
        None
        if architecture == "lstm"
        else jax.vmap(lambda s: env.get_critic_obs(s, "global_state", team="blue"))(state)[:, 0]
    )
    pi, value, _ = policy_step(
        network,
        params,
        obs["blue_0"],
        masks["blue_0"],
        carry=initial_carry(network, 2),
        reset=jnp.ones(2, bool),
        critic_obs=critic,
    )
    assert value.shape == (2,)
    assert np.all(np.isfinite(value))
    assert pi.sample(seed=jax.random.PRNGKey(13)).shape == (2,)


@pytest.mark.parametrize(
    "architecture,constrained,reference_opponent",
    [
        ("mappo", False, "learned"),
        ("lstm", True, "learned"),
        ("lstm", True, "fsm"),
        ("mappo", True, "fsm"),
    ],
)
def test_native_fsm_rollout_updates_only_blue_and_resets_reference_slots(
    architecture, constrained, reference_opponent, tmp_path
):
    from flax import serialization

    from jaxborg.actions.action_defs import BLUE_ALLOW_TRAFFIC_END
    from jaxborg.alignment_config import AlignmentConstraint
    from jaxborg.checkpoint import PolicyBundleEntry, load_jax_policy, save_jax_bundle
    from jaxborg.constants import RED_OBS_SIZE
    from jaxborg.learned_red import RED_POLICY_ACTION_DIM
    from jaxborg.reward_config import RewardConfig
    from scripts.train.algorithms import ippo_jax_joint as joint

    recipe = load(f"blue_{architecture}_alignment_bonus_a")
    arches = {team: {**team_recipe(recipe, team)["arch"], "hidden_dim": 4, "hidden_layers": 1} for team in joint.TEAMS}
    if constrained:
        arches["blue"]["value_heads"] = 2
    networks = {
        team: policy_from_arch(arches[team], action_dim=dim)
        for team, dim in (("blue", BLUE_ALLOW_TRAFFIC_END), ("red", RED_POLICY_ACTION_DIM))
    }
    ref = PolicyBundleEntry(
        init_policy_params(networks["red"], jax.random.PRNGKey(31), RED_OBS_SIZE),
        "red",
        RED_OBS_SIZE,
        RED_POLICY_ACTION_DIM,
        arches["red"],
        False,
    )
    cfg = dict(
        SEED=32,
        NUM_ENVS=2,
        NUM_STEPS=2,
        TOTAL_TIMESTEPS=4,
        NUM_MINIBATCHES=1,
        UPDATE_EPOCHS=1,
        TRAIN_VARIANT=replace(train_variant(recipe), num_steps=2, op_zone_servers=3),
        LR=0.01,
        GAMMA=1 if constrained else 0.99,
        GAE_LAMBDA=0.95,
        CLIP_EPS=0.2,
        VF_COEF=0.5,
        ENT_COEF=0.01,
        MAX_GRAD_NORM=0.5,
        NORM_REWARDS=not constrained,
        SCRIPTED_RED="fsm",
        REWARD_CONFIG=RewardConfig() if constrained else RewardConfig.from_recipe(recipe),
        ALIGNMENT_CONSTRAINT=AlignmentConstraint(
            target="A", reference_fraction=0.5, reference_opponent=reference_opponent
        ).as_dict()
        if constrained
        else None,
        REFERENCE_POLICIES=(ref,) if reference_opponent == "learned" else (),
        REFERENCE_WEIGHTS=(1.0,) if reference_opponent == "learned" else (),
        REFERENCE_FLOOR=-1.0,
    )
    env, obs, state, init, update = joint.make_joint_train(
        {team: dict(cfg) for team in joint.TEAMS}, networks, trainable_teams=("blue",)
    )
    before = init(jax.random.PRNGKey(33))
    result = update(
        before,
        state,
        obs,
        jax.random.PRNGKey(34),
        {team: joint.initial_reward_norm_state(2) for team in joint.TEAMS},
        update_idx=0,
        alignment_state=update.initial_alignment_state(),
    )
    jax.block_until_ready(result)
    after, state, obs, _, _, metrics, *_ = result
    # JIT converts scalar counters to arrays and reconstructs dictionaries;
    # serialization can differ while parameters and optimizer values agree.
    before_leaves, before_tree = jax.tree.flatten(serialization.to_state_dict(before["red"]))
    after_leaves, after_tree = jax.tree.flatten(serialization.to_state_dict(after["red"]))
    assert after_tree == before_tree
    for got, expected in zip(after_leaves, before_leaves, strict=True):
        np.testing.assert_array_equal(got, expected)
    assert after["blue"].step > 0
    assert np.isfinite(metrics["blue"]["total_loss"])
    assert metrics["red"]["updated"] == 0
    assert obs["blue_0"].shape == (2, 450)
    np.testing.assert_array_equal(
        state.opponent_id, [1, 0] if constrained and reference_opponent == "learned" else [1, 1]
    )
    np.testing.assert_array_equal(state.state.time, 0)
    if constrained:
        assert metrics["constraint"]["reference_episodes"] == 1
        assert metrics["constraint"]["reference_steps_total"] == 2
    path = tmp_path / "blue.safetensors"
    save_jax_bundle(
        path,
        {"blue": PolicyBundleEntry(after["blue"].params, "blue", 450, BLUE_ALLOW_TRAFFIC_END, arches["blue"], True)},
    )
    loaded = load_jax_policy(path, team="blue", expected_obs_dim=450)
    assert loaded.arch.get("value_heads", 1) == (2 if constrained else 1)
