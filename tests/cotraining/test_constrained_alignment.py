import copy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml
from flax import serialization, struct

from jaxborg.alignment_config import AlignmentConstraint, alignment_settings, resolve_reference_seed
from jaxborg.alignment_reference import load_reference_manifest, write_reference_manifest
from jaxborg.checkpoint import PolicyBundleEntry, load_jax_policy, save_jax_bundle
from jaxborg.constrained_alignment import constraint_step, initial_constraint_state, update_multiplier
from jaxborg.policies import init_policy_params, initial_carry, policy_from_arch, policy_step
from jaxborg.recipe import load, project_cleanrl, project_jax, team_recipe
from jaxborg.scenarios.cc4.game_variants import CIA_RESILIENCE
from jaxborg.training_resume import save_training_checkpoint, select_training_resume
from scripts.train.algorithms import ippo_jax_joint as joint


def assert_tree_equal(left, right):
    left = serialization.to_state_dict(left)
    right = serialization.to_state_dict(right)
    a, a_tree = jax.tree.flatten(left)
    b, b_tree = jax.tree.flatten(right)
    assert a_tree == b_tree
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


def test_episode_accounting_units_direction_and_no_completed_episode():
    settings = AlignmentConstraint(initial_multiplier=1, dual_lr=2, multiplier_cap=3)
    state = initial_constraint_state(settings, 3)
    ref = jnp.array([False, True, True])
    state, stats = constraint_step(state, jnp.array([-999, -3, -1]), jnp.array([True, False, False]), ref, -4, 2)
    assert stats[0] == 0
    unchanged, metrics = update_multiplier(state, stats, settings, -4, 2)
    assert unchanged.multiplier == 1
    assert np.isnan(metrics["floor_residual"])
    state, stats = constraint_step(state, jnp.array([-999, -3, -1]), jnp.array([True, True, True]), ref, -4, 2)
    assert stats[0] == 2  # Environment episodes, never replicated agent rewards.
    state, metrics = update_multiplier(state, stats, settings, -4, 2)
    assert metrics["reference_return"] == -4
    assert metrics["floor_residual"] == 0
    assert metrics["violation_frequency"] == 0.5
    assert state.reference_steps == 4
    assert state.learning_steps == 2
    np.testing.assert_array_equal(state.episode_returns, 0)
    np.testing.assert_array_equal(state.episode_lengths, 0)
    higher, metrics = update_multiplier(state, jnp.array([1, -10, 1]), settings, -4, 2)
    assert higher.multiplier == 3
    assert metrics["cap_saturated"]
    lower, _ = update_multiplier(state, jnp.array([1, 0, 0]), settings, -4, 2)
    assert lower.multiplier == 0
    fixed, _ = update_multiplier(state, jnp.array([1, -10, 1]), replace(settings, multiplier_mode="fixed"), -4, 2)
    assert fixed.multiplier == 1


@pytest.mark.parametrize("references", [1, 2, 3])
def test_policy_loss_keeps_source_units_even_in_single_source_minibatches(references):
    import optax
    from flax.training.train_state import TrainState

    net = policy_from_arch({"name": "mappo", "value_heads": 2, "hidden_dim": 4, "hidden_layers": 1}, action_dim=3)
    params = init_policy_params(net, jax.random.PRNGKey(0), 4)
    state = TrainState.create(apply_fn=net.apply, params=params, tx=optax.sgd(0.0))
    heads = jnp.broadcast_to((jnp.arange(4) >= 4 - references)[None, :, None], (1, 4, 1)).astype(jnp.int32)
    zeros = jnp.zeros((1, 4, 1))
    traj = joint.TeamTransition(
        done=jnp.ones_like(zeros),
        action=zeros.astype(jnp.int32),
        value=zeros,
        reward=jnp.where(heads, -4.0, 2.0),
        log_prob=jnp.full_like(zeros, -jnp.log(3.0)),
        obs=jnp.zeros((1, 4, 1, 4)),
        avail_actions=jnp.ones((1, 4, 1, 3)),
        actor_mask=jnp.ones_like(zeros),
        critic_mask=jnp.ones_like(zeros),
        critic_obs=jnp.zeros((1, 4, 1, net.critic_obs_dim)),
        value_head=heads,
        policy_weight=jnp.where(heads, 3.0, 1.0),
    )
    cfg = dict(
        GAMMA=1.0,
        GAE_LAMBDA=1.0,
        REFERENCE_GAE_LAMBDA=1.0,
        CLIP_EPS=0.2,
        VF_COEF=0.0,
        ENT_COEF=0.0,
        MAX_GRAD_NORM=1.0,
        NUM_MINIBATCHES=4,
        UPDATE_EPOCHS=1,
        NORMALIZE_ADVANTAGES=False,
    )
    _, _, metrics = joint._make_team_updater(net, cfg)(state, traj, jnp.zeros((4, 1)), jax.random.PRNGKey(1))
    # -(mean X + lambda * mean G) = -(2 + 3 * -4), independent of allocation.
    np.testing.assert_allclose(metrics["actor_loss"], 10.0, atol=1e-6)
    np.testing.assert_allclose(metrics["critic_loss"], 10.0, atol=1e-6)


def test_recipes_and_bonus_default(monkeypatch, tmp_path):
    monkeypatch.setattr("jaxborg.recipe._resolve_topology_bank", lambda *a, **kw: ())
    old = load("cotraining_lstm_alignment_full_c")
    assert alignment_settings(old) is None
    assert project_jax(old)["ALIGNMENT_REWARD_TYPE"] == "bonus"
    assert "value_heads" not in team_recipe(old, "blue")["arch"]
    paths = sorted(Path("recipes/cotraining/alignment/constrained").glob("*.yaml"))
    assert len(paths) == 24
    for path in paths:
        recipe = load(str(path))
        settings = alignment_settings(recipe)
        if "env_diversity" in recipe["eval"]:
            assert recipe["eval"]["env_diversity"]["baseline_recipe"] == recipe["meta"]["name"].replace(
                "_env_diversity", ""
            )
        assert settings.reference_envs(96) == 24
        assert settings.reference_opponent == "learned"
        assert settings.delta == 50
        assert recipe["train"]["teams"] == "both"
        assert recipe["train"].get("scripted_red") is None
        assert recipe["train"]["total_timesteps"] // (96 * 500) * 96 * 500 == 69_984_000
        assert team_recipe(recipe, "blue")["arch"]["value_heads"] == 2
        assert "value_heads" not in team_recipe(recipe, "red")["arch"]
        with pytest.raises(ValueError, match="Calibrate R0"):
            project_jax(recipe)
        assert recipe["train"]["alignment_constraint"]["reference_manifest"] is None
        recipe = resolve_reference_seed(recipe, 42, reference_manifest=tmp_path / "reference_seed{seed}.yaml")
        projected = project_jax(recipe)
        assert projected["ALIGNMENT_REWARD_TYPE"] == "constraint"
        assert projected["SCRIPTED_RED"] is None
        assert projected["ALIGNMENT_CONSTRAINT"]["reference_manifest"] == str(tmp_path / "reference_seed42.yaml")
        assert projected["GAMMA"] == 1
        assert not projected["NORM_REWARDS"]
        with pytest.raises(ValueError, match="JAX joint"):
            project_cleanrl(recipe)


@pytest.mark.parametrize("relative", [False, True])
def test_reference_override_uses_caller_directory_and_preserves_recipe(tmp_path, monkeypatch, relative):
    monkeypatch.chdir(tmp_path)
    recipe = load("cotraining_lstm_alignment_constraint_adaptive_c")
    path = Path("reference_seed{seed}.yaml")
    if not relative:
        path = tmp_path / path
    with pytest.raises(ValueError, match="--reference-manifest"):
        alignment_settings(recipe, require_ready=True)
    resolved = resolve_reference_seed(recipe, 42, reference_manifest=path)
    assert alignment_settings(resolved, require_ready=True).reference_manifest == str(
        tmp_path / "reference_seed42.yaml"
    )
    assert recipe["train"]["alignment_constraint"]["reference_manifest"] is None


def test_configured_reference_path_stays_relative_to_recipe(tmp_path):
    recipe = load("cotraining_lstm_alignment_constraint_adaptive_c")
    recipe["__source_path__"] = str(tmp_path / "recipes" / "constraint.yaml")
    recipe["train"]["alignment_constraint"]["reference_manifest"] = "references/seed{seed}.yaml"
    resolved = resolve_reference_seed(recipe, 100)
    assert alignment_settings(resolved, require_ready=True).reference_manifest == str(
        tmp_path / "recipes" / "references" / "seed100.yaml"
    )
    assert recipe["train"]["alignment_constraint"]["reference_manifest"] == "references/seed{seed}.yaml"
    overridden = resolve_reference_seed(recipe, 100, reference_manifest=tmp_path / "override.yaml")
    assert alignment_settings(overridden, require_ready=True).reference_manifest == str(tmp_path / "override.yaml")


def test_reference_override_rejects_bonus_recipe_and_blank_path():
    with pytest.raises(ValueError, match="requires a constraint recipe"):
        resolve_reference_seed(load("blue_mappo_unaligned"), 42, reference_manifest="reference.yaml")
    with pytest.raises(ValueError, match="nonempty path"):
        resolve_reference_seed(load("cotraining_lstm_alignment_constraint_adaptive_c"), 42, reference_manifest=" ")


def test_training_cli_passes_manifest_override(tmp_path, monkeypatch):
    import sys

    from scripts.train.algorithms import ippo_jax as trainer

    def project(recipe):
        assert alignment_settings(recipe, require_ready=True).reference_manifest == str(tmp_path / "seed100.yaml")
        raise RuntimeError("stop before topology materialization and training")

    monkeypatch.setattr(trainer, "project_jax", project)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ippo_jax",
            "--recipe",
            "cotraining_lstm_alignment_constraint_adaptive_c",
            "--seed",
            "100",
            "--reference-manifest",
            str(tmp_path / "seed{seed}.yaml"),
        ],
    )
    with pytest.raises(RuntimeError, match="stop before topology"):
        trainer.main()


@pytest.mark.parametrize(
    "key,value",
    [
        ("target", "X"),
        ("delta", -1),
        ("delta", True),
        ("reference_fraction", 0),
        ("reference_fraction", 1),
        ("dual_lr", float("nan")),
        ("attribute_gae_lambda", 1.1),
        ("multiplier_cap", 0),
        ("initial_multiplier", -1),
        ("multiplier_mode", "other"),
    ],
)
def test_invalid_settings(key, value):
    with pytest.raises(ValueError):
        AlignmentConstraint(**{key: value})


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda r: r["train"].update(alignment_reward_type="typo"), "alignment_reward_type"),
        (lambda r: r["core"].update(gamma=0.99), "gamma"),
        (lambda r: r["core"].update(norm_rewards=True), "norm_rewards"),
        (lambda r: r["train"].update(teams="blue"), "both"),
        (lambda r: r["train"].update(adaptive_updates={}), "adaptive_updates"),
        (lambda r: r["train"]["reward"].update(name="shaping"), "raw components"),
        (lambda r: r["jax"].update(num_envs=95), "integer"),
    ],
)
def test_recipe_validation(mutation, match):
    recipe = load("cotraining_lstm_alignment_constraint_adaptive_c")
    mutation(recipe)
    with pytest.raises(ValueError, match=match):
        alignment_settings(recipe)


@struct.dataclass
class SimState:
    time: jax.Array
    blue_pending_ticks: jax.Array
    red_pending_ticks: jax.Array
    red_agent_active: jax.Array


@struct.dataclass
class EnvState:
    state: SimState


class TinyEnv:
    blue_agents = ("blue_0", "blue_1")
    red_agents = ("red_0", "red_1")

    def __init__(self, networks, default_scale=1):
        self.networks = networks
        self.default_scale = default_scale

    def observation_space(self, name):
        return SimpleNamespace(shape=(4 if name.startswith("blue") else 6,))

    def get_obs(self, state):
        return {
            name: jnp.full(self.observation_space(name).shape, state.state.time / 2)
            for name in (*self.blue_agents, *self.red_agents)
        }

    def reset(self, key):
        state = EnvState(SimState(jnp.int32(0), jnp.zeros(2, jnp.int32), jnp.zeros(2, jnp.int32), jnp.ones(2, bool)))
        return self.get_obs(state), state

    def get_avail_actions(self, state):
        return {
            name: jnp.ones(3 if name.startswith("blue") else 5, bool) for name in (*self.blue_agents, *self.red_agents)
        }

    def get_critic_obs(self, state, mode, team):
        width = self.networks[team].critic_obs_dim
        return jnp.full((2, width), state.state.time / 2)

    def step(self, key, state, actions):
        done = state.state.time == 1
        state = state.replace(state=state.state.replace(time=jnp.where(done, 0, state.state.time + 1)))
        default = self.default_scale * (-2.0 - actions["blue_0"])
        target = -0.5 - actions["red_0"].astype(jnp.float32)
        info = {key: jnp.float32(0) for key in joint.REWARD_METRICS + joint.GAME_COUNTERS}
        info.update(
            reward_default=default,
            reward_ria=default,
            reward_selected=default,
            red_reward_selected=-default,
            reward_cia_c=target,
            reward_cia_i=target,
            reward_cia_a=target,
            cia_valid=jnp.float32(1),
        )
        rewards = dict.fromkeys(self.blue_agents, default) | dict.fromkeys(self.red_agents, -default)
        dones = dict.fromkeys((*self.blue_agents, *self.red_agents, "__all__"), done)
        return self.get_obs(state), state, rewards, dones, info


def build_runtime(
    monkeypatch,
    arch,
    *,
    multiplier=1,
    default_scale=1,
    red_interval=1,
    blue_only=False,
    target="C",
    bonus=False,
    reference_opponent="learned",
):
    arches = {
        team: {
            "name": arch,
            "hidden_dim": 4,
            "hidden_layers": 1,
            **({"team": team} if arch == "mappo" else {"cell": "lstm"}),
            **({"value_heads": 2} if team == "blue" and not bonus else {}),
        }
        for team in joint.TEAMS
    }
    networks = {team: policy_from_arch(arches[team], action_dim=3 if team == "blue" else 5) for team in joint.TEAMS}
    env = TinyEnv(networks, default_scale)
    monkeypatch.setattr(joint, "make_joint_jax_env", lambda *args, **kwargs: env)
    if blue_only:
        monkeypatch.setattr("jaxborg.blue_only_env.BlueOnlyCC4Env", lambda *args, **kwargs: env)
    # Distinct frozen recurrent attacker, irrespective of the learning architecture.
    ref_arch = {"name": "recurrent", "cell": "lstm", "hidden_dim": 4, "hidden_layers": 1}
    ref_net = policy_from_arch(ref_arch, action_dim=5)
    ref_params = init_policy_params(ref_net, jax.random.PRNGKey(991), 6)
    ref_params["params"]["actor_head"]["bias"] = jnp.array([-100.0, 100.0, -100.0, -100.0, -100.0])
    entry = PolicyBundleEntry(ref_params, "red", 6, 5, ref_arch, False)
    cfg = dict(
        SEED=9,
        NUM_ENVS=4,
        NUM_STEPS=2,
        TOTAL_TIMESTEPS=32,
        NUM_MINIBATCHES=2,
        UPDATE_EPOCHS=1,
        TRAIN_VARIANT=replace(CIA_RESILIENCE, num_steps=2),
        LR=0.01,
        GAMMA=1,
        GAE_LAMBDA=0.95,
        CLIP_EPS=0.2,
        VF_COEF=0.5,
        ENT_COEF=0.0,
        MAX_GRAD_NORM=1.0,
        NORM_REWARDS=False,
        ALIGNMENT_CONSTRAINT=(
            None
            if bonus
            else AlignmentConstraint(
                reference_fraction=0.5,
                initial_multiplier=multiplier,
                target=target,
                reference_opponent=reference_opponent,
            ).as_dict()
        ),
        SCRIPTED_RED="fsm" if blue_only else None,
        REFERENCE_POLICIES=(entry,) if reference_opponent == "learned" else (),
        REFERENCE_WEIGHTS=(1.0,) if reference_opponent == "learned" else (),
        REFERENCE_FLOOR=-3.0,
    )
    configs = {team: {**cfg, "UPDATE_EVERY": red_interval if team == "red" else 1} for team in joint.TEAMS}
    _, obs, state, init, update = joint.make_joint_train(
        configs, networks, trainable_teams=("blue",) if blue_only else joint.TEAMS
    )
    states = init(jax.random.PRNGKey(5))
    norms = {team: joint.initial_reward_norm_state(4) for team in joint.TEAMS}
    runtime = (states, state, obs, jax.random.PRNGKey(6), norms, update.initial_alignment_state())
    return update, runtime, entry, arches


def advance(update, runtime, index=0):
    result = update(*runtime[:5], update_idx=index, alignment_state=runtime[5])
    jax.block_until_ready(result)
    return (*result[:5], result[6]), result[5]


@pytest.mark.parametrize("arch", ["recurrent", "mappo"])
def test_fsm_constraint_uses_no_learned_reference_and_resumes(monkeypatch, arch):
    update, before, _, _ = build_runtime(monkeypatch, arch, blue_only=True, reference_opponent="fsm")
    assert before[5]["reference_carries"] == ()
    np.testing.assert_array_equal(before[5]["reference_ids"], 0)
    after, metrics = advance(update, before)
    assert_tree_equal(before[0]["red"], after[0]["red"])
    assert metrics["blue"]["updated"] == 1
    assert metrics["red"]["updated"] == 0
    assert metrics["constraint"]["target_score"] == -0.5
    # The learned reference would force action 1 and yield C=-1.5; FSM
    # placeholders are not overridden by a frozen policy in either source.
    assert metrics["constraint"]["reference_c"] == -0.5
    assert metrics["constraint"]["reference_episodes"] == 2
    assert metrics["constraint"]["reference_return"] < -3
    assert metrics["constraint"]["multiplier"] > 1
    restored = serialization.from_bytes(before, serialization.to_bytes(after))
    expected, expected_metrics = advance(update, after, 1)
    actual, actual_metrics = advance(update, restored, 1)
    assert_tree_equal(actual, expected)
    assert_tree_equal(actual_metrics, expected_metrics)


@pytest.mark.parametrize("arch", ["recurrent", "mappo"])
@pytest.mark.parametrize("target", ["C", "I", "A"])
@pytest.mark.parametrize("bonus", [False, True])
def test_blue_only_updates_blue_and_freezes_red_and_reference(monkeypatch, arch, target, bonus):
    update, before, entry, _ = build_runtime(monkeypatch, arch, blue_only=True, target=target, bonus=bonus)
    frozen = copy.deepcopy(entry.weights)
    result = update(*before[:5], update_idx=0, alignment_state=before[5])
    jax.block_until_ready(result)
    states, metrics = result[0], result[5]
    assert_tree_equal(states["red"], before[0]["red"])
    assert_tree_equal(entry.weights, frozen)
    assert states["blue"].step > before[0]["blue"].step
    assert metrics["blue"]["updated"] == 1
    assert metrics["red"]["updated"] == 0
    assert metrics["red"]["update_count"] == 0
    if not bonus:
        assert metrics["constraint"]["reference_steps_total"] == 4
        assert metrics["constraint"]["learning_steps_total"] == 4
        assert metrics["constraint"]["target_score"] == -0.5
        assert metrics["constraint"]["multiplier"] > 1
        # Serialize the full runtime, including reference identity/carry and
        # dual state; the next update must exactly match uninterrupted PPO.
        after = (*result[:5], result[6])
        restored = serialization.from_bytes(before, serialization.to_bytes(after))
        expected, expected_metrics = advance(update, after, 1)
        actual, actual_metrics = advance(update, restored, 1)
        assert_tree_equal(actual, expected)
        assert_tree_equal(actual_metrics, expected_metrics)


@pytest.mark.parametrize("arch", ["recurrent", "mappo"])
def test_constrained_runtime_freezes_reference_preserves_units_and_red_objective(monkeypatch, arch):
    update, runtime, entry, _ = build_runtime(monkeypatch, arch, multiplier=1)
    frozen = copy.deepcopy(entry.weights)
    after, metrics = advance(update, runtime)
    assert_tree_equal(entry.weights, frozen)
    assert metrics["constraint"]["reference_episodes"] == 2
    assert metrics["constraint"]["reference_c"] == -1.5
    assert metrics["constraint"]["reference_steps_total"] == 4
    assert metrics["constraint"]["learning_steps_total"] == 4
    assert metrics["constraint"]["simulation_steps_total"] == 8
    assert metrics["constraint"]["multiplier"] > 1
    assert metrics["red"]["raw_rollout_return"] == -metrics["constraint"]["target_score"]
    assert_tree_equal(runtime[4], after[4])  # No reward normalization or running moments.
    # Lambda and reference default rewards affect Blue, but cannot affect Red's
    # target-only objective or update on this identical on-policy rollout.
    other_update, other_runtime, _, _ = build_runtime(monkeypatch, arch, multiplier=4, default_scale=3)
    other, other_metrics = advance(other_update, other_runtime)
    assert_tree_equal(after[0]["red"], other[0]["red"])
    assert other_metrics["red"]["raw_rollout_return"] == metrics["red"]["raw_rollout_return"]
    assert any(
        not np.array_equal(a, b)
        for a, b in zip(jax.tree.leaves(after[0]["blue"].params), jax.tree.leaves(other[0]["blue"].params), strict=True)
    )


@pytest.mark.parametrize("arch", ["recurrent", "mappo"])
def test_constraint_checkpoint_resume_and_half_rate_red(monkeypatch, tmp_path, arch):
    update, runtime, _, arches = build_runtime(monkeypatch, arch, red_interval=2)
    after, metrics = advance(update, runtime)
    assert_tree_equal(after[0]["red"], runtime[0]["red"])
    assert metrics["red"]["updated"] == 0
    recipe = {
        "meta": {"name": "constraint_test"},
        "train": {"total_timesteps": 32, "alignment_reference_identity": {"manifest_sha256": "frozen", "floor": -3}},
        "core": {"anneal_lr": False},
    }
    path = save_training_checkpoint(
        tmp_path / "training_latest.msgpack",
        recipe=recipe,
        seed=9,
        completed_updates=1,
        rollout_steps=8,
        state=after,
        policies=arches,
    )
    resume = select_training_resume(tmp_path, recipe, 9, 8, 4, str(path))
    restored = resume.restore(runtime)
    assert_tree_equal(after, restored)
    expected, expected_metrics = advance(update, after, 1)
    actual, actual_metrics = advance(update, restored, 1)
    assert_tree_equal(actual, expected)
    assert_tree_equal(actual_metrics, expected_metrics)
    assert actual_metrics["red"]["updated"] == 1
    recipe["train"]["alignment_reference_identity"]["manifest_sha256"] = "changed"
    with pytest.raises(ValueError, match="differs in train"):
        select_training_resume(tmp_path, recipe, 9, 8, 4, str(path))


@pytest.mark.parametrize("arch", ["recurrent", "mappo"])
def test_dual_value_bundle_roundtrip_and_single_head_compatibility(tmp_path, arch):
    from jaxborg.constants import BLUE_OBS_SIZE

    obs_dim = BLUE_OBS_SIZE
    base = {"name": arch, "hidden_dim": 4, "hidden_layers": 1, **({"cell": "lstm"} if arch == "recurrent" else {})}
    for heads in (1, 2):
        spec = {**base, "value_heads": heads}
        net = policy_from_arch(spec, action_dim=3)
        params = init_policy_params(net, jax.random.PRNGKey(0), obs_dim)
        path = save_jax_bundle(
            tmp_path / f"heads_{heads}.safetensors", {"blue": PolicyBundleEntry(params, "blue", obs_dim, 3, spec)}
        )
        entry = load_jax_policy(path)
        rebuilt = policy_from_arch(entry.arch, action_dim=3)
        _, value, _ = policy_step(rebuilt, entry.weights, jnp.zeros((2, obs_dim)), carry=initial_carry(rebuilt, 2))
        assert value.shape == ((2,) if heads == 1 else (2, 2))
        assert_tree_equal(params, entry.weights)


def test_reference_manifest_rejects_checkpoint_topology_simulator_and_baseline_changes(tmp_path):
    from jaxborg.actions.action_defs import BLUE_ALLOW_TRAFFIC_END
    from jaxborg.actions.red_policy import RED_POLICY_ACTION_DIM
    from jaxborg.constants import BLUE_OBS_SIZE, RED_OBS_SIZE

    arch = {"name": "recurrent", "cell": "lstm", "hidden_dim": 4, "hidden_layers": 1}
    blue = policy_from_arch(arch, action_dim=BLUE_ALLOW_TRAFFIC_END)
    red = policy_from_arch(arch, action_dim=RED_POLICY_ACTION_DIM)
    bundle = save_jax_bundle(
        tmp_path / "reference.safetensors",
        {
            "blue": PolicyBundleEntry(
                init_policy_params(blue, jax.random.PRNGKey(0), BLUE_OBS_SIZE),
                "blue",
                BLUE_OBS_SIZE,
                BLUE_ALLOW_TRAFFIC_END,
                arch,
            ),
            "red": PolicyBundleEntry(
                init_policy_params(red, jax.random.PRNGKey(1), RED_OBS_SIZE),
                "red",
                RED_OBS_SIZE,
                RED_POLICY_ACTION_DIM,
                arch,
            ),
        },
    )
    topology = tmp_path / "topology.npz"
    topology.write_bytes(b"frozen topology")
    manifest = tmp_path / "manifest.yaml"
    write_reference_manifest(
        manifest,
        baseline=bundle,
        reds=[bundle],
        weights=[1],
        expected_return=-700,
        variant=CIA_RESILIENCE,
        topology_bank=[topology],
    )
    kwargs = dict(variant=CIA_RESILIENCE, topology_bank=[topology], blue_arch={**arch, "value_heads": 2})
    entries, weights, r0, identity = load_reference_manifest(manifest, **kwargs)
    assert len(entries) == 1 and weights == (1.0,) and r0 == -700 and len(identity) == 64
    second_topology = tmp_path / "topology2.npz"
    second_topology.write_bytes(b"second frozen topology")
    subset_manifest = tmp_path / "subset.yaml"
    write_reference_manifest(
        subset_manifest,
        baseline=bundle,
        reds=[bundle],
        weights=[1],
        expected_return=-701,
        variant=CIA_RESILIENCE,
        topology_bank=[topology, second_topology],
        calibration_topology_bank=[topology],
    )
    subset_kwargs = {**kwargs, "topology_bank": [topology, second_topology]}
    with pytest.raises(ValueError, match="calibration topology bank"):
        load_reference_manifest(subset_manifest, **subset_kwargs)
    subset = load_reference_manifest(subset_manifest, **subset_kwargs, calibration_topology_bank=[topology])
    assert subset[2] == -701
    with pytest.raises(ValueError, match="architecture"):
        load_reference_manifest(manifest, **{**kwargs, "blue_arch": {**arch, "hidden_dim": 8}})
    with pytest.raises(ValueError, match="simulator/topology"):
        load_reference_manifest(manifest, **{**kwargs, "variant": replace(CIA_RESILIENCE, num_steps=20)})
    topology.write_bytes(b"changed topology")
    with pytest.raises(ValueError, match="simulator/topology"):
        load_reference_manifest(manifest, **kwargs)
    topology.write_bytes(b"frozen topology")
    raw = yaml.safe_load(manifest.read_text())
    raw["reds"][0]["sha256"] = "changed"
    manifest.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="hash differs"):
        load_reference_manifest(manifest, **kwargs)
