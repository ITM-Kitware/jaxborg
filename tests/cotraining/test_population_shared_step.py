"""Population simulation must retain the standalone opponents' exact transitions."""

from copy import copy
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxborg.actions.action_defs import BLUE_RESTORE_START
from jaxborg.actions.red_policy import RED_POLICY_EXPLOIT_START
from jaxborg.env import ScenarioEnvState
from jaxborg.opponent_population import OPPONENT_NAMES, OpponentPopulationSettings
from jaxborg.parity.fsm_red_env import FsmRedEnvState
from jaxborg.population_env import PopulationCC4Env
from jaxborg.reward_config import RewardConfig
from jaxborg.scenarios.cc4.game_variant import GameVariant
from jaxborg.scenarios.cc4.red_fsm import FSM_SD
from jaxborg.state import create_initial_state


def _standalone_dispatch(env, scripted_envs, key, state, actions):
    """Reference implementation: dispatch complete native environment steps."""
    if int(state.opponent_id) == 0:
        _, inner, rewards, dones, info = env.joint.step_env.__wrapped__(
            env.joint, key, ScenarioEnvState(state.state, state.const), actions
        )
    else:
        scripted_env = scripted_envs[OPPONENT_NAMES[int(state.opponent_id)]]
        _, inner, rewards, dones, info = scripted_env.step_env.__wrapped__(
            scripted_env,
            key,
            FsmRedEnvState(state.state, state.const, state.extras),
            {name: actions[name] for name in env.blue_agents},
        )
        rewards = {**rewards, **{name: -rewards[env.blue_agents[0]] for name in env.red_agents}}
        dones = {**dones, **{name: dones["__all__"] for name in env.red_agents}}
    next_state = state.replace(state=inner.state, const=inner.const)
    return env.get_obs(next_state), next_state, rewards, dones, info


def _standalone_batch_step(env):
    # Invoke the actual native wrapper bodies, but compile their components
    # independently. A vmapped five-way switch would duplicate the complete
    # simulator in one enormous CPU executable just to build the oracle.
    scripted_envs = {name: copy(scripted) for name, scripted in env.scripted.items()}
    for scripted in scripted_envs.values():
        # These constructors have identical simulator settings. Reusing its
        # identity compiles one FSM engine plus one learned-Red override engine.
        scripted._env = env.joint._env
        scripted.prepare_step = jax.jit(scripted.prepare_step)
        scripted.finish_step = jax.jit(scripted.finish_step)
    reset_state = jax.jit(env._reset_state)

    def step(keys, states, actions):
        split_keys = jax.vmap(jax.random.split)(keys)
        results = []
        for index in range(len(keys)):
            state, submitted = jax.tree.map(lambda value: value[index], (states, actions))
            obs, state, rewards, dones, info = _standalone_dispatch(
                env, scripted_envs, split_keys[index, 0], state, submitted
            )
            if bool(dones["__all__"]):
                state = reset_state(state, split_keys[index, 1])
                obs = env.get_obs(state)
            results.append((obs, state, rewards, dones, info))
        return jax.tree.map(lambda *values: jnp.stack(values), *results)

    return step


@pytest.mark.slow(reason="Compiles complete population and native-reference simulator rollouts")
@pytest.mark.parametrize("red_reward,preserve", [("zero_sum", False), ("damage", True)])
def test_population_shared_simulator_matches_native_dispatch_through_reset(red_reward, preserve):
    env = PopulationCC4Env(
        GameVariant(
            "population_transition_parity",
            op_zone_servers=3,
            resilience_roles=True,
            num_steps=4,
            red_reward=red_reward,
            cage4_enhanced_obs=True,
        ),
        OpponentPopulationSettings((20, 20, 20, 20, 20), preserve_red_batch_size=preserve),
        primary_envs=5,
        training_mode=True,
        reward_config=RewardConfig("shaping", 3.0, (1.0, 0.0, 0.0)),
    )
    batch_size = 9 if preserve else 5
    keys = jax.random.split(jax.random.PRNGKey(71), batch_size)
    _, initial = env.reset_batch(keys, jax.random.PRNGKey(72))
    opponents = jnp.arange(5, dtype=jnp.int32)
    if preserve:
        opponents = jnp.concatenate((opponents, jnp.zeros(4, jnp.int32)))
    # A cumulative server-session count greater than one exposes accidental
    # application of learned Red's session-0 rule to scripted opponents.
    initial = initial.replace(
        opponent_id=opponents,
        state=initial.state.replace(
            red_server_session_count=jnp.full_like(initial.state.red_server_session_count, 7),
            fsm_host_states=jnp.full_like(initial.state.fsm_host_states, FSM_SD),
            ot_service_stopped=initial.state.host_resilience_role != 0,
        ),
    )
    step_keys = jax.random.split(jax.random.PRNGKey(73), (6, batch_size))

    def actions_for(state):
        # Restore charges Blue an action cost, distinguishing damage-mode
        # learned Red rewards from the scripted placeholder reward.
        actions = {name: jnp.full(batch_size, BLUE_RESTORE_START, jnp.int32) for name in env.blue_agents}
        actions.update(
            {
                name: RED_POLICY_EXPLOIT_START + state.const.red_start_hosts[:, index]
                for index, name in enumerate(env.red_agents)
            }
        )
        return actions

    def rollout(step):
        def advance(state, keys):
            result = step(keys, state, actions_for(state))
            return result[1], result

        return jax.jit(lambda state: jax.lax.scan(advance, state, step_keys))(initial)

    actual = rollout(env.step_batch)
    native_step = _standalone_batch_step(env)
    expected_state = initial
    expected_steps = []
    for keys in step_keys:
        result = native_step(keys, expected_state, actions_for(expected_state))
        expected_state = result[1]
        expected_steps.append(result)
    expected = expected_state, jax.tree.map(lambda *values: jnp.stack(values), *expected_steps)
    assert jax.tree.structure(actual) == jax.tree.structure(expected)
    for (path, got), want in zip(jax.tree.leaves_with_path(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got, want, err_msg=jax.tree_util.keystr(path))

    _, (observations, states, rewards, dones, info) = actual
    assert set(observations) == set(rewards) == set(env.agents)
    assert set(dones) == {*env.agents, "__all__"}
    assert observations["blue_0"].shape == (6, batch_size, 450)
    assert "reward_shaping" in info
    np.testing.assert_array_equal(info["reward_cia"][0], -60)
    np.testing.assert_array_equal(states.state.time[:, 0], [1, 2, 3, 0, 1, 2])
    np.testing.assert_array_equal(dones["__all__"][:, 0], [False, False, False, True, False, False])
    np.testing.assert_array_equal(states.state.host_resilience_role, states.extras["host_resilience_role"])
    np.testing.assert_array_equal(states.opponent_id[:3], jnp.broadcast_to(opponents, (3, batch_size)))
    np.testing.assert_array_equal(states.state.red_pending_visible_sessions[0, 0, 0], 1)
    np.testing.assert_array_equal(states.state.red_pending_visible_sessions[0, 1:5, 0], 7)
    if red_reward == "damage":
        assert np.any(np.asarray(rewards["red_0"][:3, 0] + rewards["blue_0"][:3, 0]) != 0)
    if preserve:
        np.testing.assert_array_equal(states.opponent_id[:, 5:], 0)
        assert np.all(np.asarray(states.supplemental[:, 5:]))


@pytest.mark.parametrize("primary_session_only", [None, False, True])
def test_population_primary_session_rule_uses_post_blue_pre_green_snapshot(monkeypatch, primary_session_only):
    """The mixed-batch selector must not move the FSM's session-count snapshot."""
    import jaxborg.actions.green_vmap as green_module
    import jaxborg.env as env_module

    state = create_initial_state()
    count = state.red_server_session_count.shape[0]
    state = state.replace(red_server_session_count=jnp.arange(count, dtype=jnp.int32) + 7)
    const = SimpleNamespace(host_active=jnp.ones(state.red_sessions.shape[1], dtype=jnp.bool_))
    captured = []

    def blue_step(state, *_args):
        return state.replace(red_server_session_count=state.red_server_session_count + 2)

    def green_step(state, *_args):
        return state.replace(red_server_session_count=state.red_server_session_count + 100)

    def red_step(state, _const, agent, *_args, creation_visible_sessions_override, **_kwargs):
        captured.append((agent, creation_visible_sessions_override))
        return state

    def identity(state, *_args, **_kwargs):
        return state

    monkeypatch.setattr(env_module, "process_blue_with_duration", blue_step)
    monkeypatch.setattr(green_module, "apply_green_agents_vmapped", green_step)
    monkeypatch.setattr(env_module, "process_red_with_duration", red_step)
    for name in (
        "reassign_cross_subnet_sessions",
        "apply_blue_monitor",
        "apply_red_session_check",
        "update_blue_observation_memory",
    ):
        monkeypatch.setattr(env_module, name, identity)

    blue_actions = jnp.zeros(state.blue_pending_ticks.shape[0], jnp.int32)
    env_module.apply_all_actions(
        state,
        const,
        blue_actions,
        jnp.zeros(count, jnp.int32),
        jax.random.PRNGKey(1),
        jax.random.split(jax.random.PRNGKey(2), count),
        red_primary_session_only=None if primary_session_only is None else jnp.asarray(primary_session_only),
    )
    assert [agent for agent, _ in captured] == list(range(count))
    expected = (
        jnp.ones(count, jnp.int32) if primary_session_only else state.red_server_session_count + 2 * len(blue_actions)
    )
    np.testing.assert_array_equal(jnp.array([value for _, value in captured]), expected)
