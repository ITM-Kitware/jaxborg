from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from flax.serialization import to_state_dict
from flax.training.train_state import TrainState

from jaxborg.adaptive_updates import AdaptiveUpdateSettings, initial_adaptive_update_state
from jaxborg.policies import make_jax_policy, policy_from_arch
from jaxborg.scenarios.cc4.game_variants import CC4_STOCK
from scripts.train.algorithms import ippo_jax_joint as joint


@struct.dataclass
class _FakeSimState:
    time: jax.Array
    blue_pending_ticks: jax.Array
    red_pending_ticks: jax.Array
    red_agent_active: jax.Array


@struct.dataclass
class _FakeEnvState:
    state: _FakeSimState


class _TinyJointEnv:
    """Small JAX-compatible environment used to exercise trainer plumbing."""

    blue_agents = ("blue_0",)
    red_agents = ("red_0",)

    def __init__(self, *, blue_obs_dim: int, red_obs_dim: int, blue_actions: int, red_actions: int):
        self._obs_dims = {
            **dict.fromkeys(self.blue_agents, blue_obs_dim),
            **dict.fromkeys(self.red_agents, red_obs_dim),
        }
        self._action_dims = {
            **dict.fromkeys(self.blue_agents, blue_actions),
            **dict.fromkeys(self.red_agents, red_actions),
        }

    def observation_space(self, agent: str):
        return SimpleNamespace(shape=(self._obs_dims[agent],))

    def _obs(self, state: _FakeEnvState):
        value = state.state.time.astype(jnp.float32) / 10.0
        return {agent: jnp.full((obs_dim,), value, dtype=jnp.float32) for agent, obs_dim in self._obs_dims.items()}

    def reset(self, key):
        del key
        state = _FakeEnvState(
            state=_FakeSimState(
                time=jnp.array(0, dtype=jnp.int32),
                blue_pending_ticks=jnp.zeros((len(self.blue_agents),), dtype=jnp.int32),
                red_pending_ticks=jnp.zeros((len(self.red_agents),), dtype=jnp.int32),
                red_agent_active=jnp.ones((len(self.red_agents),), dtype=jnp.bool_),
            )
        )
        return self._obs(state), state

    def get_avail_actions(self, state):
        del state
        return {agent: jnp.ones((action_dim,), dtype=jnp.bool_) for agent, action_dim in self._action_dims.items()}

    def step(self, key, state, actions):
        del key
        next_state = state.replace(state=state.state.replace(time=state.state.time + 1))
        # A non-constant payoff makes both the policy and value objectives
        # meaningful while preserving the game's zero-sum reward contract.
        blue_reward = 1.0 + 0.1 * actions["blue_0"].astype(jnp.float32)
        rewards = {**dict.fromkeys(self.blue_agents, blue_reward), **dict.fromkeys(self.red_agents, -blue_reward)}
        done = jnp.array(False)
        dones = {**dict.fromkeys(self.blue_agents + self.red_agents, done), "__all__": done}
        zero = jnp.array(0.0, dtype=jnp.float32)
        infos = {
            "reward_default": blue_reward,
            "reward_shaping": blue_reward,
            "reward_selected": blue_reward,
            "red_reward_selected": -blue_reward,
            "reward_cia": zero,
            "reward_cia_c": zero,
            "reward_cia_i": zero,
            "reward_cia_a": zero,
            "cia_valid": jnp.array(True),
            "reward_ria": blue_reward,
            "reward_lwf": zero,
            "reward_asf": zero,
            "action_cost": zero,
            "impact_count": zero,
            "green_lwf_count": zero,
            "green_asf_count": zero,
        }
        return self._obs(next_state), next_state, rewards, dones, infos


@struct.dataclass
class _TinyPopulationState:
    state: _FakeSimState
    opponent_id: jax.Array


class _TinyPopulationEnv(_TinyJointEnv):
    """Fixed test matchups with separately controllable scripted returns."""

    def __init__(self, settings, *, primary_envs=4, scripted_return=10.0, learned_return=1.0):
        super().__init__(blue_obs_dim=4, red_obs_dim=6, blue_actions=3, red_actions=5)
        self.settings = settings
        self.primary_envs = primary_envs
        self.scripted_return = scripted_return
        self.learned_return = learned_return

    def reset_batch(self, keys, topology_key):
        del topology_key
        _, inner = jax.vmap(super().reset)(keys)
        count = len(keys)
        primary = self.primary_envs if self.settings.preserve_red_batch_size else count
        # Preserve mode uses the production layout; legacy mixed batches
        # alternate learned/scripted, independent of their rewards.
        ids = jnp.arange(count) % 2
        if self.settings.percentages[0] == 0:
            ids = jnp.ones(count, dtype=jnp.int32)
        if self.settings.preserve_red_batch_size:
            ids = (jnp.arange(count) >= self.settings.primary_learned_envs(primary)).astype(jnp.int32)
        ids = jnp.where(jnp.arange(count) >= primary, 0, ids)
        state = _TinyPopulationState(inner.state, ids)
        return jax.vmap(self._obs)(state), state

    def step(self, key, state, actions):
        obs, next_state, _, dones, infos = super().step(key, state, actions)
        reward = jnp.where(state.opponent_id == 0, self.learned_return, self.scripted_return)
        infos.update(
            reward_ria=reward,
            reward_default=reward,
            reward_shaping=reward,
            reward_selected=reward,
            red_reward_selected=-reward,
        )
        return obs, next_state, {"blue_0": reward, "red_0": -reward}, dones, infos


def _config() -> dict:
    return {
        "SEED": 42,
        "NUM_ENVS": 1,
        "NUM_STEPS": 2,
        "TOTAL_TIMESTEPS": 2,
        "NUM_MINIBATCHES": 1,
        "UPDATE_EPOCHS": 1,
        "TRAIN_VARIANT": CC4_STOCK,
        "TOPOLOGY_MODE": "generative",
        "TRAINING_MODE": True,
        "LR": 1e-2,
        "GAMMA": 0.9,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "VF_COEF": 0.5,
        "ENT_COEF": 0.01,
        "MAX_GRAD_NORM": 1.0,
        "CLIP_VALUE_LOSS": False,
        "ANNEAL_LR": False,
        "NORM_REWARDS": False,
        "REWARD_SCALE": 1.0,
    }


def _tree_changed(before, after) -> bool:
    before_leaves, before_def = jax.tree.flatten(before)
    after_leaves, after_def = jax.tree.flatten(after)
    assert before_def == after_def
    return any(not np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(before_leaves, after_leaves))


def _assert_tree_exact(before, after) -> None:
    before_leaves, before_def = jax.tree.flatten(before)
    after_leaves, after_def = jax.tree.flatten(after)
    assert before_def == after_def
    for expected, actual in zip(before_leaves, after_leaves):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.fixture
def tiny_joint(monkeypatch):
    blue_obs_dim, red_obs_dim = 4, 6
    blue_action_dim, red_action_dim = 3, 5
    env = _TinyJointEnv(
        blue_obs_dim=blue_obs_dim,
        red_obs_dim=red_obs_dim,
        blue_actions=blue_action_dim,
        red_actions=red_action_dim,
    )
    monkeypatch.setattr(joint, "make_joint_jax_env", lambda *_args, **_kwargs: env)
    networks = {
        "blue": make_jax_policy("separate", action_dim=blue_action_dim, hidden_dim=8, hidden_layers=1),
        "red": make_jax_policy("separate", action_dim=red_action_dim, hidden_dim=8, hidden_layers=1),
    }
    configs = {"blue": _config(), "red": _config()}
    return networks, configs


def _one_joint_update(tiny_joint, trainable_teams):
    networks, configs = tiny_joint
    _, obs, env_state, init_states, collect_and_update = joint.make_joint_train(
        configs,
        networks,
        trainable_teams=trainable_teams,
    )
    states = init_states(jax.random.PRNGKey(3))
    before = {team: states[team].params for team in joint.TEAMS}
    reward_norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    with jax.disable_jit():
        states, _, _, _, _, metrics = collect_and_update(
            states,
            env_state,
            obs,
            jax.random.PRNGKey(7),
            reward_norm,
        )
    return before, states, metrics


def test_both_mode_updates_both_independent_policy_trees(tiny_joint):
    before, after, metrics = _one_joint_update(tiny_joint, ("blue", "red"))

    assert _tree_changed(before["blue"], after["blue"].params)
    assert _tree_changed(before["red"], after["red"].params)
    assert int(after["blue"].step) == 1
    assert int(after["red"].step) == 1
    np.testing.assert_allclose(metrics["red"]["raw_rollout_return"], -metrics["blue"]["raw_rollout_return"])


def test_single_team_mode_keeps_frozen_opponent_byte_identical(tiny_joint):
    before, after, metrics = _one_joint_update(tiny_joint, ("blue",))

    assert _tree_changed(before["blue"], after["blue"].params)
    _assert_tree_exact(before["red"], after["red"].params)
    assert int(after["blue"].step) == 1
    assert int(after["red"].step) == 0
    assert float(metrics["red"]["total_loss"]) == 0.0


@pytest.mark.parametrize("architecture", ["feedforward", "lstm"])
def test_red_half_rate_skips_complete_optimizer_updates(tiny_joint, architecture):
    networks, configs = tiny_joint
    if architecture == "lstm":
        networks = _recurrent_networks(3, 5, cell="lstm")
    for config in configs.values():
        config.update(TOTAL_TIMESTEPS=8, UPDATE_EPOCHS=2, NORM_REWARDS=True)
    configs["red"]["UPDATE_EVERY"] = 2
    _, obs, env_state, init_states, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    states = init_states(jax.random.PRNGKey(3))
    norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    rng = jax.random.PRNGKey(7)

    # Exercise both JIT branches, including a skipped update after Adam has
    # acquired nonzero moments. No production environment or training run.
    for update_idx in range(4):
        before = dict(states)
        previous_norm_count = float(norm["red"].count)
        states, env_state, obs, rng, norm, metrics = update(states, env_state, obs, rng, norm, update_idx=update_idx)
        jax.block_until_ready(metrics)
        red_updated = (update_idx + 1) % 2 == 0
        assert _tree_changed(before["blue"].params, states["blue"].params)
        assert int(states["blue"].step) == (update_idx + 1) * 2
        assert int(states["red"].step) == ((update_idx + 1) // 2) * 2
        assert float(metrics["blue"]["updated"]) == 1.0
        assert float(metrics["red"]["updated"]) == float(red_updated)
        if red_updated:
            assert _tree_changed(before["red"].params, states["red"].params)
        else:
            _assert_tree_exact(before["red"], states["red"])
            assert float(metrics["red"]["total_loss"]) == 0.0
        assert float(norm["red"].count) > previous_norm_count
        np.testing.assert_allclose(metrics["red"]["raw_rollout_return"], -metrics["blue"]["raw_rollout_return"])


def test_interval_update_requires_explicit_rollout_index(tiny_joint):
    networks, configs = tiny_joint
    configs["red"]["UPDATE_EVERY"] = 2
    _, obs, env_state, init_states, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    states = init_states(jax.random.PRNGKey(3))
    norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    with pytest.raises(ValueError, match="update_idx is required"):
        update(states, env_state, obs, jax.random.PRNGKey(7), norm)


@pytest.mark.parametrize("architecture", ["feedforward", "lstm"])
def test_adaptive_red_updates_freeze_optimizer_and_use_current_raw_return(tiny_joint, monkeypatch, architecture):
    networks, configs = tiny_joint
    if architecture == "lstm":
        networks = _recurrent_networks(3, 5, cell="lstm")
    settings = {"phase_switch_blue_updates": 4, "window_blue_updates": 2, "max_frozen_blue_rollouts": 2}
    for config in configs.values():
        config.update(TOTAL_TIMESTEPS=20, UPDATE_EPOCHS=2, NORM_REWARDS=True, ADAPTIVE_UPDATES=settings)
    configs["red"]["UPDATE_EVERY"] = 4
    original_step = _TinyJointEnv.step

    def step(env, key, state, actions):
        obs, state, rewards, dones, infos = original_step(env, key, state, actions)
        rollout = (state.state.time - 1) // 2 + 1
        reward = jnp.where(rollout <= 6, -1500.0, jnp.where(rollout <= 8, -400.0, -2500.0))
        rewards = {"blue_0": reward, "red_0": -reward}
        infos = {
            **infos,
            "reward_ria": reward,
            "reward_default": reward,
            "reward_shaping": reward,
            "reward_selected": reward,
            "red_reward_selected": -reward,
        }
        return obs, state, rewards, dones, infos

    monkeypatch.setattr(_TinyJointEnv, "step", step)
    _, obs, env_state, init_states, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    states = init_states(jax.random.PRNGKey(3))
    norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    adaptive_state = initial_adaptive_update_state(AdaptiveUpdateSettings.from_config(settings))
    rng = jax.random.PRNGKey(7)
    red_updates = 0
    for number in range(1, 11):
        before = dict(states)
        norm_count = float(norm["red"].count)
        states, env_state, obs, rng, norm, metrics, adaptive_state = update(
            states, env_state, obs, rng, norm, update_idx=number - 1, adaptive_state=adaptive_state
        )
        jax.block_until_ready(metrics)
        due = number in (4, 6, 7, 8, 10)
        red_updates += due
        assert int(states["blue"].step) == number * 2
        assert int(states["red"].step) == red_updates * 2
        assert int(metrics["blue"]["update_count"]) == number
        assert int(metrics["red"]["update_count"]) == red_updates
        assert bool(metrics["red"]["updated"]) == due
        assert bool(metrics["red"]["gate_open"]) == (number in (7, 8))
        assert bool(metrics["red"]["forced_update"]) == (number in (6, 10))
        assert float(norm["red"].count) > norm_count
        if due:
            assert _tree_changed(before["red"].params, states["red"].params)
        else:
            _assert_tree_exact(before["red"], states["red"])
            assert float(metrics["red"]["total_loss"]) == 0
        if number == 7:
            assert float(metrics["red"]["reward_window_mean"]) == -1900.0
            assert float(metrics["blue"]["raw_rollout_return"]) == -800.0


@pytest.mark.parametrize(
    "mode",
    [
        "annealed",
        "lstm",
        "adaptive_population",
        "window_population",
        "frozen_red",
        "mappo",
        "recurrent_mappo",
        "blue_fsm",
    ],
)
def test_training_resume_matches_uninterrupted_run(tiny_joint, monkeypatch, tmp_path, mode):
    from jaxborg.training_resume import LATEST_CHECKPOINT, select_training_resume
    from scripts.train.algorithms import ippo_jax as trainer

    networks, configs = tiny_joint
    arch = {"name": "separate", "hidden_dim": 8, "hidden_layers": 1}
    settings = None
    if mode in ("mappo", "recurrent_mappo"):
        env = _TinyMAPPOJointEnv(blue_obs_dim=4, red_obs_dim=6, blue_actions=3, red_actions=5)
        monkeypatch.setattr(joint, "make_joint_jax_env", lambda *_a, **_kw: env)
        arch = {"name": mode, "hidden_dim": 8, "hidden_layers": 1}
        networks = {
            team: policy_from_arch({**arch, "team": team}, action_dim=actions)
            for team, actions in (("blue", 3), ("red", 5))
        }
    if mode == "lstm":
        networks = _recurrent_networks(3, 5, cell="lstm")
        arch = {"name": "recurrent", "hidden_dim": 8, "hidden_layers": 1, "cell": "lstm"}
    if mode == "adaptive_population":
        settings = {
            "phase_switch_blue_updates": 1,
            "reward_threshold": 3.0,
            "window_blue_updates": 2,
            "max_frozen_blue_rollouts": 2,
        }
    if mode in ("adaptive_population", "window_population"):
        population = _population_test_config(preserve=True)
        monkeypatch.setattr(joint, "PopulationCC4Env", lambda variant, settings, **kw: _TinyPopulationEnv(settings))
        for config in configs.values():
            config.update(OPPONENT_POPULATION=population, NUM_ENVS=4, ADAPTIVE_UPDATES=settings)
    for team, config in configs.items():
        config.update(
            TOTAL_TIMESTEPS=4 * config["NUM_ENVS"] * config["NUM_STEPS"],
            UPDATE_EVERY=2 if team == "red" else 1,
            CHECKPOINT_EVERY_UPDATES=3 if mode == "window_population" else 2,
            NORM_REWARDS=True,
            ANNEAL_LR=mode == "annealed",
        )
    recipe = {
        "meta": {"name": "tiny_resume"},
        "algorithm": "ippo",
        "core": {"lr": 1e-2, "anneal_lr": mode == "annealed"},
        "train": {
            "teams": "blue" if mode in ("frozen_red", "blue_fsm") else "both",
            "total_timesteps": configs["blue"]["TOTAL_TIMESTEPS"],
        },
        "arch": arch,
    }
    if mode in ("mappo", "recurrent_mappo"):
        recipe["algorithm"] = "mappo"
        recipe["train"]["team_overrides"] = {"red": {"arch": {"team": "red"}}}
    trainable = ("blue",) if mode in ("frozen_red", "blue_fsm") else ("blue", "red")
    if mode == "blue_fsm":
        recipe["train"]["scripted_red"] = "fsm"
        for config in configs.values():
            config["SCRIPTED_RED"] = "fsm"
        monkeypatch.setattr(
            "jaxborg.blue_only_env.BlueOnlyCC4Env",
            lambda *a, **kw: _TinyJointEnv(blue_obs_dim=4, red_obs_dim=6, blue_actions=3, red_actions=5),
        )
    monkeypatch.setattr(trainer, "recipe_blue_obs_size", lambda _: 4)
    monkeypatch.setattr(trainer, "BLUE_ALLOW_TRAFFIC_END", 3)
    monkeypatch.setattr(trainer, "RED_OBS_SIZE", 6)
    monkeypatch.setattr(trainer, "RED_POLICY_ACTION_DIM", 5)
    monkeypatch.setattr(trainer, "project_jax", lambda _, *, team: configs[team])
    monkeypatch.setattr(trainer, "_network_from_arch", lambda _, dim: networks["blue" if dim == 3 else "red"])
    monkeypatch.setattr(trainer, "MlflowCheckpointEvaluator", lambda _: SimpleNamespace(due=lambda *_a, **_kw: False))
    monkeypatch.setattr(trainer, "start_run", lambda *_a, **_kw: SimpleNamespace(info=SimpleNamespace(run_id="test")))
    artifacts = []
    monkeypatch.setattr(trainer.mlflow, "log_artifact", lambda path, **kw: artifacts.append((Path(path).name, kw)))
    for name in ("log_metrics", "end_run"):
        monkeypatch.setattr(trainer.mlflow, name, lambda *_a, **_kw: None)
    monkeypatch.setattr("jaxborg.evaluation.post_training.run_configured_evaluations_after_training", lambda *_a: None)

    # Use a real frozen-opponent bundle, then remove it before resume: the full
    # snapshot must carry the frozen policy too, including its architecture.
    if mode == "frozen_red":
        from jaxborg.checkpoint import PolicyBundleEntry, save_jax_bundle

        _, _, _, init, _ = joint.make_joint_train(configs, networks, trainable_teams=trainable)
        opponent = tmp_path / "opponent.safetensors"
        save_jax_bundle(
            opponent, {"red": PolicyBundleEntry(init(jax.random.PRNGKey(7))["red"].params, "red", 6, 5, arch)}
        )
        monkeypatch.setattr(trainer, "resolve_train_opponents", lambda *_a, **_kw: {"red": opponent})
    else:
        monkeypatch.setattr(trainer, "resolve_train_opponents", lambda *_a, **_kw: {})

    uninterrupted = tmp_path / "uninterrupted"
    interrupted = tmp_path / "interrupted"
    uninterrupted.mkdir()
    interrupted.mkdir()
    trainer._run_joint_training(SimpleNamespace(seed=42), recipe, "tiny_resume", uninterrupted)
    rollout_steps = configs["blue"]["NUM_ENVS"] * 2
    expected = select_training_resume(uninterrupted, recipe, 42, rollout_steps, 4, "latest")
    seen_updates = []

    def make_train(*args, **kwargs):
        env, obs, env_state, init, update = joint.make_joint_train(*args, **kwargs)

        def record_update(*args, **kwargs):
            seen_updates.append(kwargs["update_idx"])
            if kwargs["update_idx"] == 2 and not recipe["train"].get("resume"):
                raise RuntimeError("interrupted")
            return update(*args, **kwargs)

        record_update.initial_alignment_state = update.initial_alignment_state
        return env, obs, env_state, init, record_update

    monkeypatch.setattr(trainer, "make_joint_train", make_train)
    if mode == "window_population":
        trainer._run_joint_training(SimpleNamespace(seed=42, stop_after_update=2), recipe, "tiny_resume", interrupted)
        assert not (interrupted / "model_tiny_resume.safetensors").exists()
    else:
        with pytest.raises(RuntimeError, match="interrupted"):
            trainer._run_joint_training(SimpleNamespace(seed=42), recipe, "tiny_resume", interrupted)
    assert select_training_resume(interrupted, recipe, 42, rollout_steps, 4, "latest").completed_updates == 2
    if mode == "frozen_red":
        opponent.unlink()
    recipe["train"]["resume"] = "latest"
    seen_updates.clear()
    trainer._run_joint_training(SimpleNamespace(seed=42), recipe, "tiny_resume", interrupted)
    assert seen_updates == [2, 3]
    actual = select_training_resume(interrupted, recipe, 42, rollout_steps, 4, "latest")
    _assert_tree_exact(expected.state, actual.state)
    assert (LATEST_CHECKPOINT, {"artifact_path": "training"}) in artifacts
    expected_rows = [json.loads(line) for line in (uninterrupted / "metrics.jsonl").read_text().splitlines()]
    actual_rows = [json.loads(line) for line in (interrupted / "metrics.jsonl").read_text().splitlines()]
    assert [row["env_steps"] for row in actual_rows] == [rollout_steps * i for i in range(1, 5)]
    for expected_row, actual_row in zip(expected_rows, actual_rows):
        for key in expected_row:
            if key.startswith(("team.", "loss_", "ppo_")):
                assert actual_row[key] == pytest.approx(expected_row[key], nan_ok=True)
    # A completed resume recreates missing final exports without any PPO work.
    final = interrupted / "model_tiny_resume.safetensors"
    final.unlink()
    seen_updates.clear()
    monkeypatch.setattr(trainer, "start_run", lambda *_a, **_kw: pytest.fail("completed resume started an empty run"))
    trainer._run_joint_training(SimpleNamespace(seed=42), recipe, "tiny_resume", interrupted)
    assert seen_updates == []
    assert final.is_file()
    if mode == "blue_fsm":
        from jaxborg.checkpoint import load_jax_policy

        assert load_jax_policy(final, team="blue").trainable
        with pytest.raises(ValueError, match="red"):
            load_jax_policy(final, team="red")


def test_adaptive_update_requires_explicit_schedule_state(tiny_joint):
    networks, configs = tiny_joint
    for config in configs.values():
        config["ADAPTIVE_UPDATES"] = {}
    _, obs, env_state, init_states, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    states = init_states(jax.random.PRNGKey(3))
    norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    with pytest.raises(ValueError, match="adaptive_state and update_idx are required"):
        update(states, env_state, obs, jax.random.PRNGKey(7), norm, update_idx=0)


@pytest.mark.parametrize("population_mode", [None, False, True])
def test_adaptive_training_loop_preserves_schedule_and_logs_decisions(
    tiny_joint, monkeypatch, tmp_path, population_mode
):
    from scripts.train.algorithms import ippo_jax as trainer

    networks, configs = tiny_joint
    settings = {
        "phase_switch_blue_updates": 4,
        "reward_threshold": 3.0,  # The tiny environment's raw return is below 3.
        "window_blue_updates": 1,
        "max_frozen_blue_rollouts": 2,
    }
    for team, config in configs.items():
        config.update(TOTAL_TIMESTEPS=12, UPDATE_EVERY=4 if team == "red" else 1, ADAPTIVE_UPDATES=settings)
    recipe = {
        "meta": {"name": "tiny_adaptive"},
        "algorithm": "ippo",
        "core": {"lr": 1e-2},
        "train": {"teams": "both"},
        "arch": {"name": "shared"},
    }
    if population_mode is not None:
        population = _population_test_config(preserve=population_mode)
        recipe["train"]["opponent_population"] = population
        for config in configs.values():
            config.update(OPPONENT_POPULATION=population, NUM_ENVS=4, TOTAL_TIMESTEPS=48)
        monkeypatch.setattr(
            joint, "PopulationCC4Env", lambda variant, settings, **kw: _TinyPopulationEnv(settings, scripted_return=1.0)
        )
    monkeypatch.setattr(trainer, "project_jax", lambda _recipe, *, team: configs[team])
    monkeypatch.setattr(trainer, "resolve_train_opponents", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        trainer,
        "_network_from_arch",
        lambda _arch, action_dim: networks["red" if action_dim == trainer.RED_POLICY_ACTION_DIM else "blue"],
    )
    monkeypatch.setattr(
        trainer, "MlflowCheckpointEvaluator", lambda _recipe: SimpleNamespace(due=lambda *_a, **_kw: False)
    )
    monkeypatch.setattr(trainer, "start_run", lambda *_a, **_kw: SimpleNamespace(info=SimpleNamespace(run_id="test")))
    logged = []
    monkeypatch.setattr(trainer.mlflow, "log_metrics", lambda values, **_kw: logged.append(values))
    monkeypatch.setattr(trainer.mlflow, "log_artifact", lambda *_a, **_kw: None)
    monkeypatch.setattr(trainer.mlflow, "end_run", lambda: None)
    bundles, sidecars = [], []
    monkeypatch.setattr(trainer, "save_jax_bundle", lambda path, policies, **kw: bundles.append((policies, kw)))
    monkeypatch.setattr(trainer, "write_sidecar", lambda path, recipe, **kw: sidecars.append((recipe, kw)) or path)
    monkeypatch.setattr("jaxborg.evaluation.post_training.run_configured_evaluations_after_training", lambda *_a: None)

    trainer._run_joint_training(SimpleNamespace(seed=42), recipe, "tiny_adaptive", tmp_path)

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert [row["team.red.updated"] for row in rows] == [0, 0, 0, 1, 0, 1]
    assert [row["team.red.adaptive_phase"] for row in rows] == [1, 1, 1, 1, 2, 2]
    assert [row["team.red.frozen_rollouts"] for row in rows] == [0, 0, 0, 0, 1, 0]
    assert rows[-1]["team.blue.update_count"] == 6
    assert rows[-1]["team.red.update_count"] == 2
    assert rows[-1]["team.red.forced_update"] == 1
    assert logged[-2]["team.red.forced_update"] == 1  # Final per-update MLflow record.
    if population_mode is not None:
        assert rows[-1]["population.mixed_blue_return"] == 2
        assert rows[-1]["population.fsm.observed_percentage"] == 50
        assert rows[-1]["population.supplemental_env_steps_total"] == (24 if population_mode else 0)
        assert rows[-1]["population.simulation_env_steps_total"] == (72 if population_mode else 48)
        assert rows[-1]["team.red.usable_env_steps"] == (8 if population_mode else 4)
        assert logged[-2]["population.mixed_blue_return"] == 2
        assert sidecars[-1][0]["train"]["opponent_population"] == population
        assert bundles[-1][1]["provenance"]["total_steps"] == 48
        assert set(bundles[-1][0]) == {"blue", "red"}


def test_half_rate_optimizer_anneals_over_scheduled_updates():
    config = {**_config(), "ANNEAL_LR": True, "NUM_UPDATES": 4, "UPDATE_EVERY": 2}
    optimizer = joint._make_optimizer(config)
    params = jnp.array(0.0)
    state = optimizer.init(params)
    rates = []
    for _ in range(2):
        delta, state = optimizer.update(jnp.array(1.0), state, params)
        rates.append(float(-delta))
    np.testing.assert_allclose(rates, [config["LR"], config["LR"] / 2], rtol=1e-4)


def test_jitted_update_accepts_aliased_reward_normalizer_leaves(tiny_joint):
    networks, configs = tiny_joint
    configs["blue"]["NORM_REWARDS"] = True
    configs["red"]["NORM_REWARDS"] = True
    _, obs, env_state, init_states, collect_and_update = joint.make_joint_train(
        configs,
        networks,
        trainable_teams=("blue", "red"),
    )
    states = init_states(jax.random.PRNGKey(13))
    # This deliberately reuses one pytree (and therefore the same scalar
    # buffers) for both teams. Donating the nested argument makes XLA reject
    # precisely this valid construction as a duplicate donated buffer.
    shared_norm = joint.initial_reward_norm_state(1)
    norm_states = {"blue": shared_norm, "red": shared_norm}

    states, _, _, _, norm_states, metrics = collect_and_update(
        states,
        env_state,
        obs,
        jax.random.PRNGKey(17),
        norm_states,
    )
    jax.block_until_ready(metrics)

    assert int(states["blue"].step) == 1
    assert int(states["red"].step) == 1
    assert float(norm_states["blue"].mean) > 0.0
    assert float(norm_states["red"].mean) < 0.0


def test_joint_train_forwards_shared_topology_bank(tiny_joint, monkeypatch):
    networks, configs = tiny_joint
    fake_env = joint.make_joint_jax_env(None)
    bank = (Path("shape_00.snapshot.npz"), Path("shape_01.snapshot.npz"))
    for config in configs.values():
        config["TOPOLOGY_BANK"] = bank

    captured = {}

    def capture_factory(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return fake_env

    monkeypatch.setattr(joint, "make_joint_jax_env", capture_factory)
    joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))

    assert captured["kwargs"]["topology_path"] == list(bank)


def test_joint_trainer_selects_batched_step_and_legacy_benchmark_path(tiny_joint):
    networks, configs = tiny_joint
    env = joint.make_joint_jax_env(None)
    calls = []

    def batched_step(keys, states, actions):
        calls.append(True)
        return jax.vmap(env.step)(keys, states, actions)

    env.step_batch = batched_step
    results = []
    for use_batched_reset in (True, False):
        _, obs, state, init_states, update = joint.make_joint_train(
            configs,
            networks,
            trainable_teams=("blue", "red"),
            use_batched_reset=use_batched_reset,
        )
        states = init_states(jax.random.PRNGKey(3))
        norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
        result = update(states, state, obs, jax.random.PRNGKey(7), norm)
        results.append(jax.block_until_ready(result))
        assert len(calls) == 1
    # TrainState carries different static optimizer functions in each build;
    # compare the numerical leaves, including parameters and optimizer state.
    for a, b in zip(jax.tree.leaves(results[0]), jax.tree.leaves(results[1]), strict=True):
        np.testing.assert_array_equal(a, b)


def test_joint_train_rejects_different_team_topology_banks(tiny_joint):
    networks, configs = tiny_joint
    configs["blue"]["TOPOLOGY_BANK"] = (Path("blue.snapshot.npz"),)
    configs["red"]["TOPOLOGY_BANK"] = (Path("red.snapshot.npz"),)

    with pytest.raises(ValueError, match="red must share TOPOLOGY_BANK"):
        joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))


def test_joint_train_rejects_diversified_bank_smaller_than_parallel_batch(tiny_joint):
    networks, configs = tiny_joint
    for config in configs.values():
        config["NUM_ENVS"] = 3
        config["TOPOLOGY_BANK"] = (Path("shape_00.snapshot.npz"), Path("shape_01.snapshot.npz"))

    with pytest.raises(ValueError, match=r"bank_size >= NUM_ENVS"):
        joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))


def test_actor_and_critic_masks_update_only_their_separate_heads():
    network = make_jax_policy("separate", action_dim=3, hidden_dim=8, hidden_layers=1)
    params = network.init(jax.random.PRNGKey(11), jnp.zeros((4,), dtype=jnp.float32))
    config = _config()
    updater = joint._make_team_updater(network, config)

    obs = jnp.arange(2 * 1 * 2 * 4, dtype=jnp.float32).reshape((2, 1, 2, 4)) / 10.0
    avail = jnp.ones((2, 1, 2, 3), dtype=jnp.bool_)
    pi, value = network.apply(params, obs, avail)
    action = jnp.array([[[0, 1]], [[2, 0]]], dtype=jnp.int32)
    common = dict(
        done=jnp.zeros((2, 1, 2), dtype=jnp.float32),
        action=action,
        value=value,
        reward=jnp.array([[[1.0, -0.5]], [[-0.25, 2.0]]], dtype=jnp.float32),
        log_prob=pi.log_prob(action),
        obs=obs,
        avail_actions=avail,
    )

    def run(actor_mask, critic_mask):
        state = TrainState.create(apply_fn=network.apply, params=params, tx=optax.adam(1e-2))
        trajectory = joint.TeamTransition(
            **common,
            actor_mask=jnp.full((2, 1, 2), actor_mask, dtype=jnp.float32),
            critic_mask=jnp.full((2, 1, 2), critic_mask, dtype=jnp.float32),
        )
        with jax.disable_jit():
            updated, _, _ = updater(state, trajectory, jnp.zeros((1, 2)), jax.random.PRNGKey(12))
        return updated.params

    critic_only = run(actor_mask=0.0, critic_mask=1.0)
    actor_only = run(actor_mask=1.0, critic_mask=0.0)

    _assert_tree_exact(params["params"]["actor_head"], critic_only["params"]["actor_head"])
    assert _tree_changed(params["params"]["critic_head"], critic_only["params"]["critic_head"])
    assert _tree_changed(params["params"]["actor_head"], actor_only["params"]["actor_head"])
    _assert_tree_exact(params["params"]["critic_head"], actor_only["params"]["critic_head"])


def test_joint_metrics_expose_reward_components_and_absolute_game_counters(tiny_joint):
    """Absolute counters and per-component payoffs must survive to the metrics.

    The zero-sum total cannot separate "Red improved" from "Blue regressed";
    these fields are the only unconfounded progress signal in a co-training run.
    """
    _, _, metrics = _one_joint_update(tiny_joint, ("blue", "red"))

    for team in joint.TEAMS:
        assert metrics[team]["reward_default"] == metrics[team]["raw_rollout_return"]
        assert metrics[team]["reward_shaping"] == metrics[team]["raw_rollout_return"]
    for counter in joint.GAME_COUNTERS:
        assert counter in metrics["game"]
        assert float(metrics["game"][counter]) >= 0.0

    for team in joint.TEAMS:
        components = [float(metrics[team][name]) for name in joint.REWARD_COMPONENTS]
        np.testing.assert_allclose(
            sum(components),
            float(metrics[team]["raw_rollout_return"]),
            rtol=1e-5,
            atol=1e-5,
        )

    for name in joint.REWARD_COMPONENTS:
        np.testing.assert_allclose(metrics["red"][name], -metrics["blue"][name])


GAMMA = 0.99
LAMBDA = 0.95


def _traj(rewards, values, done, critic_mask):
    """Build a single-env, single-agent TeamTransition of shape (T, 1, 1)."""

    def col(x):
        return jnp.asarray(x, dtype=jnp.float32).reshape(len(x), 1, 1)

    n = len(rewards)
    return joint.TeamTransition(
        done=col(done),
        action=jnp.zeros((n, 1, 1), dtype=jnp.int32),
        value=col(values),
        reward=col(rewards),
        log_prob=jnp.zeros((n, 1, 1), dtype=jnp.float32),
        obs=jnp.zeros((n, 1, 1, 1), dtype=jnp.float32),
        avail_actions=jnp.ones((n, 1, 1, 1), dtype=jnp.float32),
        actor_mask=col(critic_mask),
        critic_mask=col(critic_mask),
    )


def _gae(rewards, values, done, critic_mask, last_value=0.0):
    adv, targets = joint.compute_gae(
        _traj(rewards, values, done, critic_mask),
        jnp.full((1, 1), last_value, dtype=jnp.float32),
        gamma=GAMMA,
        gae_lambda=LAMBDA,
    )
    return np.asarray(adv).reshape(-1), np.asarray(targets).reshape(-1)


def _textbook_gae(rewards, values, done, last_value=0.0):
    """Reference GAE with every row a decision point."""
    adv = np.zeros(len(rewards))
    running, next_value = 0.0, last_value
    for t in reversed(range(len(rewards))):
        alive = 1.0 - done[t]
        delta = rewards[t] + GAMMA * next_value * alive - values[t]
        running = delta + GAMMA * LAMBDA * alive * running
        adv[t] = running
        next_value = values[t]
    return adv


def test_compute_gae_matches_textbook_when_every_row_is_live():
    """Blue's critic_mask is all ones, so its credit assignment must not move."""
    rng = np.random.default_rng(0)
    rewards = rng.normal(size=12)
    values = rng.normal(size=12)
    done = np.zeros(12)
    done[7] = 1.0

    adv, targets = _gae(rewards, values, done, np.ones(12), last_value=0.5)

    np.testing.assert_allclose(adv, _textbook_gae(rewards, values, done, 0.5), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(targets, adv + values, rtol=1e-5, atol=1e-5)


def test_credit_crosses_a_dormancy_gap_instead_of_being_zeroed():
    """A payoff after Red is revived must reach the action taken before eviction.

    Conflating dormancy with termination made this advantage exactly 0, which
    is what trained Red to be myopic.
    """
    rewards = [0.0, 0.0, 0.0, 0.0, 10.0]
    live = [1.0, 0.0, 0.0, 0.0, 1.0]
    adv, _ = _gae(rewards, np.zeros(5), np.zeros(5), live)

    # Four steps of gamma*lambda decay between the two live rows.
    np.testing.assert_allclose(adv[0], 10.0 * (GAMMA * LAMBDA) ** 4, rtol=1e-5)
    assert adv[0] > 7.0


def test_payoff_earned_during_dormancy_reaches_the_preceding_live_row():
    """Gap rows fold their team payoff into the bootstrap rather than dropping it."""
    adv, _ = _gae([0.0, 5.0, 0.0], np.zeros(3), np.zeros(3), [1.0, 0.0, 1.0])

    np.testing.assert_allclose(adv[0], GAMMA * 5.0, rtol=1e-5)


def test_dormant_rows_emit_no_advantage_of_their_own():
    adv, _ = _gae([1.0, 2.0, 3.0, 4.0], np.zeros(4), np.zeros(4), [1.0, 0.0, 0.0, 1.0])

    assert adv[1] == 0.0
    assert adv[2] == 0.0


def test_real_termination_still_cuts_the_bootstrap():
    """done must remain a hard barrier; only dormancy became permeable."""
    done = [0.0, 0.0, 0.0, 1.0, 0.0]
    adv, _ = _gae([0.0, 0.0, 0.0, 0.0, 10.0], np.zeros(5), done, np.ones(5))

    assert adv[0] == 0.0
    np.testing.assert_allclose(adv[4], 10.0, rtol=1e-5)


# --- recurrent architectures ------------------------------------------------
#
# A sequence policy changes two things in this trainer: the rollout threads a
# hidden state through `env_step`, and the PPO update minibatches whole
# trajectories instead of shuffled rows. Everything else — GAE, the masks, the
# metrics — is shared with the feedforward path and covered above.


def _recurrent_networks(blue_action_dim: int, red_action_dim: int, **arch):
    spec = {"name": "recurrent", "hidden_dim": 8, "hidden_layers": 1, "activation": "tanh"}
    spec.update(arch)
    return {
        "blue": policy_from_arch(spec, action_dim=blue_action_dim),
        "red": policy_from_arch(spec, action_dim=red_action_dim),
    }


@pytest.fixture
def tiny_joint_recurrent(monkeypatch):
    blue_obs_dim, red_obs_dim = 4, 6
    blue_action_dim, red_action_dim = 3, 5
    env = _TinyJointEnv(
        blue_obs_dim=blue_obs_dim,
        red_obs_dim=red_obs_dim,
        blue_actions=blue_action_dim,
        red_actions=red_action_dim,
    )
    monkeypatch.setattr(joint, "make_joint_jax_env", lambda *_args, **_kwargs: env)
    return _recurrent_networks(blue_action_dim, red_action_dim), {"blue": _config(), "red": _config()}


@pytest.mark.parametrize("cell", ["gru", "lstm"])
def test_recurrent_joint_update_trains_both_teams_including_the_cell(cell, monkeypatch):
    """End to end: rollout, sequence minibatching, and gradients into the RNN."""
    env = _TinyJointEnv(blue_obs_dim=4, red_obs_dim=6, blue_actions=3, red_actions=5)
    monkeypatch.setattr(joint, "make_joint_jax_env", lambda *_args, **_kwargs: env)
    networks = _recurrent_networks(3, 5, cell=cell)

    before, after, metrics = _one_joint_update((networks, {"blue": _config(), "red": _config()}), ("blue", "red"))

    for team in joint.TEAMS:
        assert _tree_changed(before[team], after[team].params)
        cell_params = after[team].params["params"]["trunk"]["ScannedRNN_0"]
        assert _tree_changed(before[team]["params"]["trunk"]["ScannedRNN_0"], cell_params)
        assert np.isfinite(float(metrics[team]["total_loss"]))


def test_recurrent_rollout_is_not_memoryless(tiny_joint_recurrent):
    """The hidden state must reach the stored log-probs.

    `_TinyJointEnv` emits an observation that is a function of the timestep, so
    a memoryless policy would produce identical logits for identical
    observations. Two rollout steps see different observations here; what this
    pins down is that the trained parameters include the recurrent cell, i.e.
    the value the update backpropagates through is the sequence model's.
    """
    networks, configs = tiny_joint_recurrent
    module = networks["blue"]
    params = joint.init_policy_params(module, jax.random.PRNGKey(0), 4)
    obs = jnp.ones((1, 4), dtype=jnp.float32)

    carry = joint.initial_carry(module, 1)
    first, _, carry = joint.policy_step(module, params, obs, carry=carry)
    second, _, _ = joint.policy_step(module, params, obs, carry=carry)

    assert not np.allclose(np.asarray(first.logits), np.asarray(second.logits), atol=1e-6)


def test_recurrent_updater_rejects_a_minibatch_count_that_splits_a_sequence(tiny_joint_recurrent):
    """Sequences are the atom of a recurrent minibatch, so env x agent divides."""
    networks, configs = tiny_joint_recurrent
    configs["blue"]["NUM_MINIBATCHES"] = 2  # env x agent is 1 here
    updater = joint._make_team_updater(networks["blue"], configs["blue"])
    module = networks["blue"]
    params = joint.init_policy_params(module, jax.random.PRNGKey(0), 4)
    state = TrainState.create(apply_fn=module.apply, params=params, tx=optax.adam(1e-2))
    trajectory = joint.TeamTransition(
        done=jnp.zeros((2, 1, 1), dtype=jnp.float32),
        action=jnp.zeros((2, 1, 1), dtype=jnp.int32),
        value=jnp.zeros((2, 1, 1), dtype=jnp.float32),
        reward=jnp.zeros((2, 1, 1), dtype=jnp.float32),
        log_prob=jnp.zeros((2, 1, 1), dtype=jnp.float32),
        obs=jnp.zeros((2, 1, 1, 4), dtype=jnp.float32),
        avail_actions=jnp.ones((2, 1, 1, 3), dtype=jnp.bool_),
        actor_mask=jnp.ones((2, 1, 1), dtype=jnp.float32),
        critic_mask=jnp.ones((2, 1, 1), dtype=jnp.float32),
        reset=jnp.zeros((2, 1, 1), dtype=jnp.bool_),
    )
    with pytest.raises(ValueError, match="env x agent"):
        updater(state, trajectory, jnp.zeros((1, 1)), jax.random.PRNGKey(1), init_carry=joint.initial_carry(module, 1))


def test_recurrent_updater_refuses_to_guess_the_window_start_state(tiny_joint_recurrent):
    networks, configs = tiny_joint_recurrent
    updater = joint._make_team_updater(networks["blue"], configs["blue"])
    with pytest.raises(ValueError, match="hidden state the rollout window started from"):
        updater(None, None, None, None)


def test_blue_sequences_restart_only_on_termination():
    done = jnp.array([[0.0, 1.0]], dtype=jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(joint.next_sequence_reset("blue", done, None)),
        np.array([[False, True]]),
    )


def test_red_sequences_restart_when_a_dormant_agent_is_revived():
    """Dormancy is a gap for GAE but a boundary for memory.

    `compute_gae` deliberately lets credit cross a dormancy gap, so `done`
    stays clear there. The hidden state must not: a revived Red agent holds a
    session somewhere else, and its predecessor's belief is misinformation.
    """
    done = jnp.zeros((1, 3), dtype=jnp.float32)
    active_before = jnp.array([[True, False, True]])

    np.testing.assert_array_equal(
        np.asarray(joint.next_sequence_reset("red", done, active_before)),
        np.array([[False, True, False]]),
    )
    # Termination still resets regardless of activity.
    np.testing.assert_array_equal(
        np.asarray(joint.next_sequence_reset("red", jnp.ones((1, 3), dtype=jnp.float32), active_before)),
        np.array([[True, True, True]]),
    )


class _TinyMAPPOJointEnv(_TinyJointEnv):
    blue_agents = tuple(f"blue_{i}" for i in range(5))
    red_agents = tuple(f"red_{i}" for i in range(6))

    def get_critic_obs(self, env_state, critic_input, *, team="blue"):
        from jaxborg.critic_observations import critic_obs_size

        # Distinguishable pre-step, next-step and per-agent values catch time
        # shifts or agent permutations independently of the simulator builder.
        value = env_state.state.time.astype(jnp.float32) + (10 if team == "red" else 0)
        n = len(self.red_agents if team == "red" else self.blue_agents)
        return jnp.full((n, critic_obs_size(critic_input, team=team)), value).at[:, -n:].set(jnp.eye(n))


@pytest.fixture
def tiny_mappo(monkeypatch, request):
    env = _TinyMAPPOJointEnv(blue_obs_dim=4, red_obs_dim=6, blue_actions=3, red_actions=5)
    monkeypatch.setattr(joint, "make_joint_jax_env", lambda *_args, **_kwargs: env)
    arch = getattr(request, "param", "mappo")
    networks = {
        team: policy_from_arch({"name": arch, "team": team, "hidden_dim": 8, "hidden_layers": 1}, action_dim=actions)
        for team, actions in (("blue", 3), ("red", 5))
    }
    configs = {"blue": _config(), "red": _config()}
    configs["blue"]["CLIP_VALUE_LOSS"] = True
    configs["red"]["CLIP_VALUE_LOSS"] = True
    return networks, configs


@pytest.mark.parametrize("mode", ["global_state", "joint_observations"])
@pytest.mark.parametrize("ippo_team", [None, "blue", "red"])
@pytest.mark.parametrize("tiny_mappo", ["mappo", "recurrent_mappo"], indirect=True)
def test_jitted_mappo_trains_each_actor_and_central_critic(tiny_mappo, mode, ippo_team):
    networks, configs = tiny_mappo
    networks = {team: network.clone(critic_input=mode) for team, network in networks.items()}
    if ippo_team is not None:
        networks[ippo_team] = make_jax_policy(
            "shared", action_dim=networks[ippo_team].action_dim, hidden_dim=8, hidden_layers=1
        )
        configs[ippo_team]["CLIP_VALUE_LOSS"] = False
    for config in configs.values():
        config.update(NUM_ENVS=2, NUM_STEPS=3, TOTAL_TIMESTEPS=6, NUM_MINIBATCHES=2)
    _, obs, env_state, init_states, collect_and_update = joint.make_joint_train(
        configs, networks, trainable_teams=("blue", "red")
    )
    states = init_states(jax.random.PRNGKey(3))
    before = jax.tree.map(lambda x: np.array(x, copy=True), {t: states[t].params for t in joint.TEAMS})
    norm = {t: joint.initial_reward_norm_state(2) for t in joint.TEAMS}
    states, _, _, _, _, metrics = collect_and_update(states, env_state, obs, jax.random.PRNGKey(7), norm)
    jax.block_until_ready(metrics)

    for team in joint.TEAMS:
        if joint.has_centralized_critic(networks[team]):
            for subtree in ("actor_head", "critic_head"):
                assert _tree_changed(before[team]["params"][subtree], states[team].params["params"][subtree])
            if joint.is_recurrent(networks[team]):
                for role in ("actor", "critic"):
                    subtree = f"{role}_trunk"
                    assert _tree_changed(
                        before[team]["params"][subtree]["ScannedRNN_0"],
                        states[team].params["params"][subtree]["ScannedRNN_0"],
                    )
        else:
            assert _tree_changed(before[team], states[team].params)
        assert int(states[team].step) == 2
        assert np.isfinite(float(metrics[team]["total_loss"]))
    np.testing.assert_allclose(metrics["red"]["raw_rollout_return"], -metrics["blue"]["raw_rollout_return"])


@pytest.mark.parametrize("tiny_mappo", ["mappo", "recurrent_mappo"], indirect=True)
def test_mappo_stores_pre_action_world_state_and_bootstraps_next_state(tiny_mappo, monkeypatch):
    original = joint._make_team_updater
    checked = []

    def checked_updater(network, config):
        update = original(network, config)

        def run(state, traj, last_value, rng, init_carry=None):
            if joint.has_centralized_critic(network):
                n, obs_dim, offset = (5, 4, 0) if network.team == "blue" else (6, 6, 10)
                assert traj.critic_obs.shape == (2, 1, n, network.critic_obs_dim)
                for step in range(2):
                    np.testing.assert_array_equal(traj.critic_obs[step, 0, :, 0], np.full(n, step + offset))
                    np.testing.assert_array_equal(traj.critic_obs[step, 0, :, -n:], np.eye(n))
                _, stored_value, carry = joint.policy_sequence(
                    network,
                    state.params,
                    traj.obs[:, 0],
                    traj.avail_actions[:, 0],
                    carry=init_carry,
                    reset=None if traj.reset is None else traj.reset[:, 0],
                    critic_obs=traj.critic_obs[:, 0],
                )
                np.testing.assert_allclose(stored_value, traj.value[:, 0], rtol=1e-5, atol=1e-7)
                final_world = jnp.full((n, network.critic_obs_dim), 2.0 + offset).at[:, -n:].set(jnp.eye(n))
                _, expected, _ = joint.policy_step(
                    network, state.params, jnp.full((n, obs_dim), 0.2), carry=carry, critic_obs=final_world
                )
                np.testing.assert_allclose(last_value[0], expected, rtol=1e-5, atol=1e-7)
                checked.append(network.team)
            else:
                assert traj.critic_obs is None
            return update(state, traj, last_value, rng, init_carry)

        return run

    monkeypatch.setattr(joint, "_make_team_updater", checked_updater)
    _one_joint_update(tiny_mappo, ("blue", "red"))
    assert checked == ["blue", "red"]


@pytest.mark.parametrize("frozen_team", ["blue", "red"])
@pytest.mark.parametrize("tiny_mappo", ["mappo", "recurrent_mappo"], indirect=True)
def test_frozen_mappo_needs_only_local_observations(tiny_mappo, monkeypatch, frozen_team):
    original = _TinyMAPPOJointEnv.get_critic_obs

    def only_trainable_world_state(self, env_state, critic_input, *, team):
        assert team != frozen_team, "frozen MAPPO actors must not request world state"
        return original(self, env_state, critic_input, team=team)

    monkeypatch.setattr(_TinyMAPPOJointEnv, "get_critic_obs", only_trainable_world_state)
    trainable_team = "red" if frozen_team == "blue" else "blue"
    before, after, _ = _one_joint_update(tiny_mappo, (trainable_team,))
    _assert_tree_exact(before[frozen_team], after[frozen_team].params)
    assert _tree_changed(before[trainable_team], after[trainable_team].params)


@pytest.mark.parametrize("tiny_mappo", ["mappo", "recurrent_mappo"], indirect=True)
def test_red_mappo_masks_dormant_and_busy_agents_and_final_bootstrap(tiny_mappo, monkeypatch):
    original_step = _TinyMAPPOJointEnv.step
    original_updater = joint._make_team_updater
    checked = []

    def step(self, key, state, actions):
        obs, env_state, rewards, dones, infos = original_step(self, key, state, actions)
        sim = env_state.state.replace(
            red_agent_active=env_state.state.red_agent_active.at[0].set(False),
            red_pending_ticks=env_state.state.red_pending_ticks.at[1].set(1),
        )
        return obs, env_state.replace(state=sim), rewards, dones, infos

    def updater(network, config):
        update = original_updater(network, config)

        def run(state, traj, last_value, rng, init_carry=None):
            if network.team == "red":
                np.testing.assert_array_equal(traj.actor_mask[:, 0, 0], [1, 0])
                np.testing.assert_array_equal(traj.critic_mask[:, 0, 0], [1, 0])
                np.testing.assert_array_equal(traj.actor_mask[:, 0, 1], [1, 0])
                np.testing.assert_array_equal(traj.critic_mask[:, 0, 1], [1, 1])
                np.testing.assert_array_equal(traj.done, np.zeros((2, 1, 6)))
                assert float(last_value[0, 0]) == 0.0
                assert traj.critic_obs is not None
                checked.append(True)
            return update(state, traj, last_value, rng, init_carry)

        return run

    monkeypatch.setattr(_TinyMAPPOJointEnv, "step", step)
    monkeypatch.setattr(joint, "_make_team_updater", updater)
    _, _, metrics = _one_joint_update(tiny_mappo, ("blue", "red"))
    assert checked == [True]
    assert np.isfinite(float(metrics["red"]["total_loss"]))


def test_red_mappo_rejects_blue_critic_layout(tiny_mappo):
    networks, configs = tiny_mappo
    networks["red"] = networks["red"].clone(team="blue")
    with pytest.raises(ValueError, match="red MAPPO policy requires arch.team: red"):
        joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))


def test_mappo_updater_refuses_actor_only_values(tiny_mappo):
    networks, configs = tiny_mappo
    updater = joint._make_team_updater(networks["blue"], configs["blue"])
    with pytest.raises(ValueError, match="require stored critic_obs"):
        updater(None, _traj([0.0], [0.0], [0.0], [1.0]), None, None)


def test_mappo_large_critic_gradients_do_not_suppress_actor_update(tiny_mappo):
    networks, configs = tiny_mappo
    network = networks["blue"]
    params = joint.init_policy_params(network, jax.random.PRNGKey(0), 4)
    obs = jax.random.normal(jax.random.PRNGKey(1), (2, 1, 5, 4))
    world = jax.random.normal(jax.random.PRNGKey(2), (2, 1, 5, network.critic_obs_dim))
    pi, value, _ = joint.policy_step(network, params, obs, critic_obs=world)
    action = pi.sample(seed=jax.random.PRNGKey(3))
    traj = joint.TeamTransition(
        done=jnp.zeros((2, 1, 5)),
        action=action,
        value=value,
        reward=jnp.broadcast_to(jnp.array([1.0, -1.0])[:, None, None], (2, 1, 5)),
        log_prob=pi.log_prob(action),
        obs=obs,
        avail_actions=jnp.ones((2, 1, 5, 3), dtype=jnp.bool_),
        actor_mask=jnp.ones((2, 1, 5)),
        critic_mask=jnp.ones((2, 1, 5)),
        critic_obs=world,
    )

    def run(value_weight):
        config = dict(configs["blue"], VF_COEF=value_weight, MAX_GRAD_NORM=0.05)
        # SGD reveals gradient scaling directly; Adam's first step could hide
        # an erroneous shared actor+critic clipping factor.
        state = TrainState.create(apply_fn=network.apply, params=params, tx=optax.sgd(0.1))
        updater = joint._make_team_updater(network, config)
        with jax.disable_jit():
            updated, _, _ = updater(state, traj, jnp.zeros((1, 5)), jax.random.PRNGKey(4))
        return updated.params

    ordinary, huge_critic = run(1.0), run(1e6)
    assert _tree_changed(params["params"]["actor_head"], ordinary["params"]["actor_head"])
    _assert_tree_exact(ordinary["params"]["actor_head"], huge_critic["params"]["actor_head"])


@pytest.mark.slow(reason="compiles the full CC4 simulator for a MAPPO/MAPPO integration update")
def test_real_cc4_mappo_joint_update():
    """Exercise actual CC4 reset, centralized observations, step and PPO in JIT."""
    from jaxborg.actions.encoding import BLUE_ALLOW_TRAFFIC_END
    from jaxborg.learned_red import RED_POLICY_ACTION_DIM
    from jaxborg.recipe import train_variant

    networks = {
        "blue": policy_from_arch(
            {"name": "mappo", "hidden_dim": 8, "hidden_layers": 1}, action_dim=BLUE_ALLOW_TRAFFIC_END
        ),
        "red": policy_from_arch(
            {"name": "mappo", "team": "red", "hidden_dim": 8, "hidden_layers": 1}, action_dim=RED_POLICY_ACTION_DIM
        ),
    }
    configs = {team: dict(_config(), TRAIN_VARIANT=train_variant({})) for team in joint.TEAMS}
    configs["blue"]["CLIP_VALUE_LOSS"] = True
    configs["red"]["CLIP_VALUE_LOSS"] = True
    env, obs, env_state, init_states, collect = joint.make_joint_train(configs, networks, trainable_teams=joint.TEAMS)
    assert len(env.blue_agents) == 5 and len(env.red_agents) == 6
    states = init_states(jax.random.PRNGKey(20))
    norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    states, _, _, _, _, metrics = collect(states, env_state, obs, jax.random.PRNGKey(21), norm)
    jax.block_until_ready(metrics)
    for team in joint.TEAMS:
        assert int(states[team].step) == 1
        assert np.isfinite(float(metrics[team]["total_loss"]))


@pytest.mark.parametrize("architecture", ["shared", "recurrent", "mappo", "recurrent_mappo"])
def test_enhanced_obs_joint_update(architecture, monkeypatch):
    """The actual rollout, PPO minibatches, and both optimizers accept 402-wide Blue inputs."""
    from jaxborg.blue_observation_contract import blue_obs_size
    from jaxborg.critic_observations import critic_obs_size
    from jaxborg.scenarios.cc4.game_variant import GameVariant

    class EnhancedEnv(_TinyMAPPOJointEnv):
        def get_critic_obs(self, env_state, critic_input, *, team="blue"):
            n = len(self.blue_agents if team == "blue" else self.red_agents)
            width = critic_obs_size(critic_input, team=team, cage4_enhanced_obs=True)
            return jnp.full((n, width), env_state.state.time.astype(jnp.float32))

    env = EnhancedEnv(blue_obs_dim=blue_obs_size(True), red_obs_dim=706, blue_actions=3, red_actions=5)
    monkeypatch.setattr(joint, "make_joint_jax_env", lambda *_args, **_kwargs: env)
    networks = {}
    configs = {"blue": _config(), "red": _config()}
    for team, action_dim in [("blue", 3), ("red", 5)]:
        arch = dict(name=architecture, hidden_dim=8, hidden_layers=1)
        if architecture == "recurrent":
            arch.update(cell="lstm")
        if architecture in ("mappo", "recurrent_mappo"):
            arch.update(team=team, cage4_enhanced_obs=True, critic_input="joint_observations")
        networks[team] = policy_from_arch(arch, action_dim=action_dim)
        configs[team]["TRAIN_VARIANT"] = GameVariant(name="enhanced", cage4_enhanced_obs=True)
    _, obs, env_state, init_states, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    states = init_states(jax.random.PRNGKey(3))
    before = jax.tree.map(lambda x: np.array(x, copy=True), {t: states[t].params for t in joint.TEAMS})
    norm = {t: joint.initial_reward_norm_state(1) for t in joint.TEAMS}
    states, _, _, _, _, metrics = update(states, env_state, obs, jax.random.PRNGKey(7), norm)
    jax.block_until_ready(metrics)
    for team in joint.TEAMS:
        assert _tree_changed(before[team], states[team].params)
        assert np.isfinite(float(metrics[team]["total_loss"]))


@pytest.mark.parametrize("red_mode", ["zero_sum", "damage"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("schedule", ["every_rollout", "half_rate", "adaptive"])
def test_joint_training_uses_selected_shaping_and_reports_both(tiny_joint, monkeypatch, red_mode, normalize, schedule):
    from dataclasses import replace

    from jaxborg.reward_config import RewardConfig

    original = _TinyJointEnv.step

    def shaped_step(self, key, state, actions):
        obs, state, rewards, dones, info = original(self, key, state, actions)
        default = info["reward_default"] - 3.0
        shaped = default - 10.0
        red = -shaped if red_mode == "zero_sum" else -(info["reward_ria"] - 10.0)
        info.update(
            reward_default=default,
            reward_shaping=shaped,
            reward_selected=shaped,
            red_reward_selected=red,
            reward_cia=jnp.float32(-10),
            reward_cia_c=jnp.float32(-10),
            action_cost=jnp.float32(-1),
            reward_asf=jnp.float32(-2),
        )
        return obs, state, {"blue_0": shaped, "red_0": red}, dones, info

    monkeypatch.setattr(_TinyJointEnv, "step", shaped_step)
    networks, configs = tiny_joint
    settings = {
        "phase_switch_blue_updates": 0,
        "window_blue_updates": 1,
        # Default return is above this threshold; shaped return is below it.
        "reward_threshold": -10.0,
        "max_frozen_blue_rollouts": 2,
    }
    for cfg in configs.values():
        cfg["TRAIN_VARIANT"] = replace(CC4_STOCK, red_reward=red_mode)
        cfg["REWARD_CONFIG"] = RewardConfig("shaping", 1, (1, 0, 0))
        cfg["NORM_REWARDS"] = normalize
        cfg["TOTAL_TIMESTEPS"] = 4
        if schedule == "adaptive":
            cfg["ADAPTIVE_UPDATES"] = settings
    configs["red"]["UPDATE_EVERY"] = 2 if schedule == "half_rate" else 1
    _, obs, env_state, init_states, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    states = init_states(jax.random.PRNGKey(3))
    norm = {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS}
    rng = jax.random.PRNGKey(7)
    adaptive_state = (
        initial_adaptive_update_state(AdaptiveUpdateSettings.from_config(settings)) if schedule == "adaptive" else None
    )
    for index in range(2):
        before = dict(states)
        result = update(states, env_state, obs, rng, norm, update_idx=index, adaptive_state=adaptive_state)
        states, env_state, obs, rng, norm, metrics = result[:6]
        blue, red = metrics["blue"], metrics["red"]
        assert float(blue["reward_shaping"] - blue["reward_default"]) == pytest.approx(-20)
        assert float(blue["raw_rollout_return"]) == pytest.approx(float(blue["reward_shaping"]))
        assert float(red["raw_rollout_return"]) == pytest.approx(float(red["reward_shaping"]))
        expected_sum = 0 if red_mode == "zero_sum" else -6
        assert float(blue["raw_rollout_return"] + red["raw_rollout_return"]) == pytest.approx(expected_sum)
        if normalize:
            assert float(blue["mean_rollout_return"]) != pytest.approx(float(blue["raw_rollout_return"]))
        due = schedule == "every_rollout" or index == 1
        assert bool(red["updated"]) == due
        assert _tree_changed(before["blue"].params, states["blue"].params)
        if due:
            assert _tree_changed(before["red"].params, states["red"].params)
        else:
            _assert_tree_exact(before["red"], states["red"])
        if schedule == "adaptive":
            adaptive_state = result[6]
            assert float(red["reward_window_mean"]) == pytest.approx(float(blue["raw_rollout_return"]))
            assert not bool(red["gate_open"])
            assert bool(red["forced_update"]) == (index == 1)


def _population_test_config(*, preserve=False, learned=50):
    return {
        "enabled": True,
        "preserve_red_batch_size": preserve,
        "blue": [{"opponent": "cotrained", "percentage": learned}, {"opponent": "fsm", "percentage": 100 - learned}],
    }


def _population_update(
    tiny_joint,
    monkeypatch,
    *,
    preserve=False,
    learned=50,
    scripted_return=10.0,
    learned_return=1.0,
    architecture="feedforward",
    adaptive=False,
    normalize=True,
    trainable_teams=("blue", "red"),
):
    networks, configs = tiny_joint
    settings = _population_test_config(preserve=preserve, learned=learned)
    for cfg in configs.values():
        cfg.update(
            NUM_ENVS=4, NUM_MINIBATCHES=4, TOTAL_TIMESTEPS=8, NORM_REWARDS=normalize, OPPONENT_POPULATION=settings
        )
        if trainable_teams == ("blue",):
            cfg["SCRIPTED_RED"] = "fsm"
        if adaptive:
            cfg["ADAPTIVE_UPDATES"] = {
                "phase_switch_blue_updates": 0,
                "window_blue_updates": 1,
                "reward_threshold": 5.0,
                "max_frozen_blue_rollouts": 2,
            }
    if architecture == "lstm":
        networks = _recurrent_networks(3, 5, cell="lstm")
    elif architecture == "mappo":
        networks = {
            team: policy_from_arch({"name": "mappo", "team": team, "hidden_dim": 8, "hidden_layers": 1}, action_dim=dim)
            for team, dim in (("blue", 3), ("red", 5))
        }
        monkeypatch.setattr(_TinyPopulationEnv, "get_critic_obs", _TinyMAPPOJointEnv.get_critic_obs, raising=False)
    monkeypatch.setattr(
        joint,
        "PopulationCC4Env",
        lambda variant, settings, **kw: _TinyPopulationEnv(
            settings, primary_envs=kw["primary_envs"], scripted_return=scripted_return, learned_return=learned_return
        ),
    )
    _, obs, env_state, initialize, update = joint.make_joint_train(configs, networks, trainable_teams=trainable_teams)
    states = initialize(jax.random.PRNGKey(5))
    norm = {team: joint.initial_reward_norm_state(4) for team in joint.TEAMS}
    schedule = (
        initial_adaptive_update_state(AdaptiveUpdateSettings.from_config(configs["blue"]["ADAPTIVE_UPDATES"]))
        if adaptive
        else None
    )
    result = update(states, env_state, obs, jax.random.PRNGKey(6), norm, update_idx=0, adaptive_state=schedule)
    jax.block_until_ready(result)
    return states, result


@pytest.mark.parametrize("architecture", ["feedforward", "lstm", "mappo"])
def test_blue_only_population_updates_blue_and_freezes_red(tiny_joint, monkeypatch, architecture):
    before, result = _population_update(
        tiny_joint, monkeypatch, architecture=architecture, trainable_teams=("blue",), learned=0
    )
    states, _, _, _, _, metrics = result
    assert _tree_changed(before["blue"].params, states["blue"].params)
    _assert_tree_exact(before["red"], states["red"])
    assert int(states["blue"].ppo_updates) == 1
    assert int(states["red"].ppo_updates) == 0
    assert metrics["population"]["fsm.observed_percentage"] == 100
    assert metrics["population"]["cotrained.episodes"] == 0
    assert metrics["blue"]["raw_rollout_return"] == 20


@pytest.mark.parametrize("red_mode", ["zero_sum", "damage"])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("preserve", [False, True])
def test_population_alignment_uses_selected_rewards_and_learned_red_samples(
    tiny_joint, monkeypatch, red_mode, normalize, preserve
):
    from dataclasses import replace

    from jaxborg.reward_config import RewardConfig

    original = _TinyPopulationEnv.step

    def shaped_step(self, key, state, actions):
        obs, state, _, dones, info = original(self, key, state, actions)
        default = info["reward_default"] - 3.0
        shaped = default - 10.0
        red = -shaped if red_mode == "zero_sum" else -info["reward_ria"] + 10.0
        info.update(
            reward_default=default,
            reward_shaping=shaped,
            reward_selected=shaped,
            red_reward_selected=red,
            reward_cia=jnp.float32(-10),
            reward_cia_c=jnp.float32(-10),
            action_cost=jnp.float32(-1),
            reward_asf=jnp.float32(-2),
        )
        return obs, state, {"blue_0": shaped, "red_0": red}, dones, info

    monkeypatch.setattr(_TinyPopulationEnv, "step", shaped_step)
    for cfg in tiny_joint[1].values():
        cfg["TRAIN_VARIANT"] = replace(CC4_STOCK, red_reward=red_mode)
        cfg["REWARD_CONFIG"] = RewardConfig("shaping", 1, (1, 0, 0))
    before, result = _population_update(
        tiny_joint, monkeypatch, preserve=preserve, scripted_return=20, adaptive=True, normalize=normalize
    )
    states, _, _, _, _, metrics, _ = result
    blue, red, population = metrics["blue"], metrics["red"], metrics["population"]
    assert blue["reward_default"] == 15
    assert blue["reward_shaping"] == blue["raw_rollout_return"] == -5
    assert blue["reward_cia"] == -20
    assert red["reward_default"] == (4 if red_mode == "zero_sum" else -2)
    assert red["reward_shaping"] == red["raw_rollout_return"] == (24 if red_mode == "zero_sum" else 18)
    assert red["reward_cia"] == 20
    assert red["usable_env_steps"] == (8 if preserve else 4)
    assert population["mixed_blue_return"] == -5
    assert population["cotrained.blue_return"] == -24
    assert population["fsm.blue_return"] == 14
    assert metrics["game"]["red_return"] == (5 if red_mode == "zero_sum" else -1)
    assert red["reward_window_mean"] == -5
    assert not red["gate_open"] and not red["updated"]
    _assert_tree_exact(before["red"], states["red"])
    assert _tree_changed(before["blue"].params, states["blue"].params)
    if normalize:
        assert float(blue["mean_rollout_return"]) != pytest.approx(-5)
    else:
        assert blue["mean_rollout_return"] == -5
        assert red["mean_rollout_return"] == red["raw_rollout_return"]


def test_population_undefined_scripted_cia_does_not_contaminate_learned_red(tiny_joint, monkeypatch):
    original = _TinyPopulationEnv.step

    def step(self, key, state, actions):
        obs, next_state, rewards, dones, info = original(self, key, state, actions)
        valid = state.opponent_id == 0
        info.update(
            cia_valid=valid,
            reward_shaping=jnp.where(valid, info["reward_shaping"], jnp.nan),
            **{
                key: jnp.where(valid, info[key], jnp.nan)
                for key in joint.REWARD_METRICS
                if key.startswith("reward_cia")
            },
        )
        return obs, next_state, rewards, dones, info

    monkeypatch.setattr(_TinyPopulationEnv, "step", step)
    _, result = _population_update(tiny_joint, monkeypatch)
    red = result[5]["red"]
    assert red["raw_rollout_return"] == red["reward_shaping"] == -2
    assert red["reward_cia"] == 0


@pytest.mark.parametrize("architecture", ["feedforward", "lstm", "mappo"])
@pytest.mark.parametrize("preserve", [False, True])
def test_population_updates_both_teams_with_correct_batch_membership(tiny_joint, monkeypatch, architecture, preserve):
    before, result = _population_update(tiny_joint, monkeypatch, architecture=architecture, preserve=preserve)
    states, _, _, _, norms, metrics = result
    assert _tree_changed(before["blue"].params, states["blue"].params)
    assert _tree_changed(before["red"].params, states["red"].params)
    assert int(states["red"].ppo_updates) == 1
    assert int(states["blue"].ppo_updates) == 1
    if architecture == "lstm":
        # One sequence per minibatch: exactly two Red sequences are masked
        # in default mode, and neither may advance the optimizer.
        assert int(states["red"].step) == (4 if preserve else 2)
    assert metrics["blue"]["raw_rollout_return"] == 11.0
    assert metrics["red"]["raw_rollout_return"] == -2.0
    assert metrics["red"]["usable_env_steps"] == (8 if preserve else 4)
    assert norms["blue"].count == pytest.approx(8.0001)
    assert norms["red"].count == pytest.approx((8 if preserve else 4) + 0.0001)
    assert metrics["population"]["supplemental_env_steps"] == (4 if preserve else 0)
    assert metrics["population"]["simulation_env_steps"] == (12 if preserve else 8)
    assert metrics["population"]["fsm.observed_percentage"] == 50
    assert metrics["population"]["fsm.episodes"] == 2
    assert metrics["population"]["fsm.blue_return"] == 20
    assert metrics["population"]["cotrained.blue_return"] == 2
    assert metrics["population"]["mixed_blue_return"] == 11


@pytest.mark.parametrize("architecture", ["feedforward", "lstm", "mappo"])
def test_preserved_red_reuses_unique_primary_and_supplemental_sequences(tiny_joint, monkeypatch, architecture):
    original_reset = _TinyPopulationEnv.reset_batch
    original_updater = joint._make_team_updater
    for team, cfg in tiny_joint[1].items():
        cfg["TEST_TEAM"] = team

    def tagged_reset(self, keys, topology_key):
        _, state = original_reset(self, keys, topology_key)
        state = state.replace(state=state.state.replace(time=jnp.arange(len(keys), dtype=jnp.int32) * 10))
        return jax.vmap(self._obs)(state), state

    def checked_updater(network, config):
        updater = original_updater(network, config)
        indices = np.array([0, 1, 2, 3] if config["TEST_TEAM"] == "blue" else [0, 1, 4, 5])

        def check(traj, carry):
            # Each physical game has a distinct observation tag, retained at
            # both timesteps. This catches duplicated, omitted, or interleaved
            # sequences even when all rewards and activity masks are equal.
            np.testing.assert_allclose(traj.obs[:, :, 0, 0], indices[None, :] + np.array([[0], [0.1]]), atol=1e-6)
            np.testing.assert_array_equal(traj.critic_mask, 1)
            if config["TEST_TEAM"] == "red":
                np.testing.assert_array_equal(traj.sample_mask, 1)
            if carry is not None:
                assert all(leaf.shape[0] == 4 for leaf in jax.tree.leaves(carry))

        def update(state, traj, last_value, rng, init_carry=None):
            jax.debug.callback(check, traj, init_carry)
            return updater(state, traj, last_value, rng, init_carry=init_carry)

        return update

    monkeypatch.setattr(_TinyPopulationEnv, "reset_batch", tagged_reset)
    monkeypatch.setattr(joint, "_make_team_updater", checked_updater)
    _, result = _population_update(tiny_joint, monkeypatch, preserve=True, architecture=architecture)
    assert result[1].opponent_id.shape == (6,)
    assert result[5]["red"]["usable_env_steps"] == 8


@pytest.mark.parametrize("architecture", ["feedforward", "lstm"])
def test_population_scripted_rewards_change_blue_and_gate_but_not_red(tiny_joint, monkeypatch, architecture):
    _, first = _population_update(tiny_joint, monkeypatch, architecture=architecture, scripted_return=10, adaptive=True)
    _, second = _population_update(
        tiny_joint, monkeypatch, architecture=architecture, scripted_return=100, adaptive=True
    )
    _assert_tree_exact(to_state_dict(first[0]["red"]), to_state_dict(second[0]["red"]))
    _assert_tree_exact(first[4]["red"], second[4]["red"])
    assert _tree_changed(first[0]["blue"].params, second[0]["blue"].params)
    assert first[5]["red"]["reward_window_mean"] == 11
    assert second[5]["red"]["reward_window_mean"] == 101
    _, closed = _population_update(
        tiny_joint, monkeypatch, architecture=architecture, scripted_return=-10, adaptive=True
    )
    assert closed[5]["red"]["gate_open"] == 0
    assert closed[5]["red"]["updated"] == 0
    assert first[5]["red"]["gate_open"] == 1


@pytest.mark.parametrize("preserve", [False, True])
def test_population_all_scripted_still_advances_mixed_gate(tiny_joint, monkeypatch, preserve):
    before, result = _population_update(tiny_joint, monkeypatch, learned=0, preserve=preserve, adaptive=True)
    states, _, _, _, norms, metrics, schedule = result
    assert metrics["red"]["reward_window_mean"] == 20
    assert metrics["red"]["gate_open"] == 1
    assert schedule.window_count == 1
    assert metrics["red"]["updated"] == int(preserve)
    assert _tree_changed(before["blue"].params, states["blue"].params)
    if not preserve:
        _assert_tree_exact(before["red"], states["red"])
        _assert_tree_exact(norms["red"], joint.initial_reward_norm_state(4))
        assert metrics["red"]["raw_rollout_return"] == 0
        assert schedule.frozen_rollouts == 1


def test_population_supplemental_returns_do_not_enter_adaptive_gate(tiny_joint, monkeypatch):
    _, first = _population_update(tiny_joint, monkeypatch, learned=0, preserve=True, adaptive=True, learned_return=1)
    _, second = _population_update(tiny_joint, monkeypatch, learned=0, preserve=True, adaptive=True, learned_return=100)
    assert first[5]["red"]["reward_window_mean"] == second[5]["red"]["reward_window_mean"] == 20
    _assert_tree_exact(to_state_dict(first[0]["blue"]), to_state_dict(second[0]["blue"]))
    _assert_tree_exact(first[4]["blue"], second[4]["blue"])
    assert first[5]["red"]["raw_rollout_return"] == -2
    assert second[5]["red"]["raw_rollout_return"] == -200


@pytest.mark.parametrize(
    "config",
    [
        None,
        {"enabled": False},
        _population_test_config(learned=100),
        _population_test_config(learned=100, preserve=True),
    ],
)
def test_population_disabled_or_pure_cotraining_keeps_legacy_results(tiny_joint, config):
    networks, configs = tiny_joint

    def run():
        _, obs, state, initialize, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
        return update(
            initialize(jax.random.PRNGKey(8)),
            state,
            obs,
            jax.random.PRNGKey(9),
            {team: joint.initial_reward_norm_state(1) for team in joint.TEAMS},
        )

    expected = run()
    for cfg in configs.values():
        cfg["OPPONENT_POPULATION"] = config
    actual = run()
    _assert_tree_exact(to_state_dict(expected), to_state_dict(actual))


def test_population_empty_batch_freezes_red_with_existing_adam_moments(tiny_joint, monkeypatch):
    _, first = _population_update(tiny_joint, monkeypatch, adaptive=True)
    states, env_state, obs, rng, norms, _, schedule = first
    networks, configs = tiny_joint
    _, _, _, _, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
    env_state = env_state.replace(opponent_id=jnp.ones_like(env_state.opponent_id))
    result = update(states, env_state, obs, rng, norms, update_idx=1, adaptive_state=schedule)
    _assert_tree_exact(to_state_dict(states["red"]), to_state_dict(result[0]["red"]))
    assert states["red"].step > 0
    for field in ("mean", "var", "count"):
        np.testing.assert_array_equal(getattr(norms["red"], field), getattr(result[4]["red"], field))
    assert result[5]["red"]["updated"] == 0
    assert result[5]["red"]["reward_window_mean"] == 20


def test_explicit_bonus_alignment_matches_omitted_setting(tiny_joint):
    _, expected, expected_metrics = _one_joint_update(tiny_joint, ("blue", "red"))
    _, configs = tiny_joint
    for config in configs.values():
        config["ALIGNMENT_REWARD_TYPE"] = "bonus"
        config["ALIGNMENT_CONSTRAINT"] = None
    _, actual, actual_metrics = _one_joint_update(tiny_joint, ("blue", "red"))
    _assert_tree_exact(to_state_dict(actual), to_state_dict(expected))
    _assert_tree_exact(actual_metrics, expected_metrics)


def test_frozen_mix_preserves_learning_batch_and_uses_each_reference(tiny_joint, monkeypatch):
    from dataclasses import replace

    networks, configs = tiny_joint
    for cfg in configs.values():
        cfg.update(NUM_ENVS=6, TRAIN_VARIANT=replace(CC4_STOCK, num_steps=2))
    red = networks["red"]
    fixed = [joint.init_policy_params(red, jax.random.PRNGKey(i), 6) for i in range(3)]
    original = _TinyJointEnv.step

    def score(self, key, state, actions):
        obs, next_state, rewards, dones, infos = original(self, key, state, actions)
        result = actions["red_0"].astype(jnp.float32)
        infos.update(reward_selected=result, red_reward_selected=-result)
        rewards = {**dict.fromkeys(self.blue_agents, result), **dict.fromkeys(self.red_agents, -result)}
        return obs, next_state, rewards, dones, infos

    monkeypatch.setattr(_TinyJointEnv, "step", score)

    def evaluate(pool):
        configs["blue"]["FROZEN_RED_WEIGHTS"] = pool
        _, obs, env_state, init, update = joint.make_joint_train(configs, networks, trainable_teams=("blue", "red"))
        state = init(jax.random.PRNGKey(3))
        norms = {team: joint.initial_reward_norm_state(6) for team in joint.TEAMS}
        result = update(state, env_state, obs, jax.random.PRNGKey(7), norms, update_idx=0)
        return result[0], result[5]

    one, m1 = evaluate(fixed[:1])
    several, m3 = evaluate(fixed)
    _assert_tree_exact(one["red"].params, several["red"].params)
    assert int(m1["frozen"]["opponent_0_games"]) == 3
    assert all(int(m3["frozen"][f"opponent_{i}_games"]) == 1 for i in range(3))
    for m in (m1, m3):
        parts = m["frozen"]
        expected = (parts["learning_return"] + parts["frozen_return"]) / 2
        np.testing.assert_allclose(m["blue"]["raw_rollout_return"], expected, rtol=1e-6)
