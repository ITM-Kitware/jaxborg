import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import struct

from jaxborg.env import ScenarioEnvState
from jaxborg.opponent_population import OpponentPopulationSettings
from jaxborg.parity.fsm_red_env import FsmStepContext
from jaxborg.population_env import PopulationCC4Env
from jaxborg.reward_config import RewardConfig
from jaxborg.scenarios.cc4.game_variant import GameVariant


@struct.dataclass
class _Sim:
    time: jax.Array
    knowledge: jax.Array
    host_resilience_role: jax.Array


class _Joint:
    blue_agents = ("blue_0",)
    red_agents = ("red_0",)

    def __init__(self):
        self._env = self

    def reset(self, key):
        state = ScenarioEnvState(
            _Sim(jnp.int32(0), jnp.int32(7), jnp.zeros(3, jnp.int32)), jax.random.randint(key, (), 0, 16)
        )
        return self.get_obs(state), state

    def reset_at_topology(self, key, index):
        _, state = self.reset(key)
        state = state.replace(const=jnp.int32(index))
        return self.get_obs(state), state

    def reset_batch(self, keys, topology_key):
        assert len(keys) <= 16
        indices = jax.random.permutation(topology_key, 16)[: len(keys)]
        return jax.vmap(self.reset_at_topology)(keys, indices)

    def _reset_state(self, state, key):
        return self.reset(key)[1]

    def get_obs(self, state):
        return {
            name: jnp.stack((state.state.knowledge, state.const)).astype(jnp.float32)
            for name in self.blue_agents + self.red_agents
        }

    def _translate_actions(self, key, state, actions):
        del key, state
        return {**actions, "red_0": jnp.int32(0)}

    def step_env(self, key, state, actions, red_primary_session_only=None):
        del key, red_primary_session_only
        state = state.replace(state=state.state.replace(time=state.state.time + 1))
        done = state.state.time >= 2
        source = actions["red_0"]
        return (
            self.get_obs(state),
            state,
            {"blue_0": source.astype(jnp.float32), "red_0": -source.astype(jnp.float32)},
            {"blue_0": done, "red_0": done, "__all__": done},
            {"source": source},
        )


class _Scripted(_Joint):
    def __init__(self, source):
        super().__init__()
        self.source = source

    def _strip_inactive_red_reset_knowledge(self, state):
        return state.replace(state=state.state.replace(knowledge=jnp.int32(-1)))

    def step_env(self, key, state, actions):
        key, inner, actions, context = self.prepare_step(key, state, actions)
        _, inner, rewards, dones, info = super().step_env(key, inner, actions)
        inner = self.finish_step(inner, context)
        state = state.replace(state=inner.state)
        return (
            {"blue_0": self.get_obs(state)["blue_0"]},
            state,
            {"blue_0": rewards["blue_0"]},
            {"blue_0": dones["blue_0"], "__all__": dones["__all__"]},
            info,
        )

    def prepare_step(self, key, state, actions):
        assert set(actions) == {"blue_0"}
        assert "host_resilience_role" in state.extras
        values = jnp.array([self.source], dtype=jnp.int32)
        context = FsmStepContext(state.state, values, values, values, jnp.ones(1, dtype=jnp.bool_))
        return key, ScenarioEnvState(state.state, state.const), {**actions, "red_0": values[0]}, context

    def finish_step(self, state, context):
        # Represent selector-side and post-step FSM bookkeeping, both of
        # which the adapter must preserve verbatim rather than reimplement.
        return state.replace(state=state.state.replace(knowledge=state.state.knowledge + context.target_hosts[0]))


@pytest.fixture
def cheap_native_envs(monkeypatch):
    import jaxborg.population_env as module

    monkeypatch.setattr(module, "make_joint_jax_env", lambda *a, **kw: _Joint())
    ids = {"fsm": 1, "cia_c": 2, "cia_i": 3, "cia_a": 4, "aggressive": 5, "stealthy": 6, "impact": 7}
    monkeypatch.setattr(module, "make_jax_env", lambda variant, **kw: _Scripted(ids[variant.red_agent]))
    monkeypatch.setattr(module, "assign_resilience_roles_from_const", lambda const, key: jnp.array([1, 2, 3]))
    return module


def _env(percentages=(75, 25, 0, 0, 0), preserve=False, primary_envs=16):
    return PopulationCC4Env(
        GameVariant("population_test"), OpponentPopulationSettings(percentages, preserve), primary_envs=primary_envs
    )


def test_hmarl_and_cia_population_routes_each_script_and_keeps_episode_identity(cheap_native_envs):
    env = _env((0, 50, 50 / 6, 50 / 6, 50 / 6, 50 / 6, 50 / 6, 50 / 6))
    _, states = env.reset_batch(jax.random.split(jax.random.PRNGKey(3), 7), jax.random.PRNGKey(4))
    states = states.replace(opponent_id=jnp.arange(1, 8))
    actions = {"blue_0": jnp.zeros(7, jnp.int32), "red_0": jnp.zeros(7, jnp.int32)}
    _, next_states, rewards, _, infos = jax.vmap(env.step_env)(
        jax.random.split(jax.random.PRNGKey(5), 7), states, actions
    )
    np.testing.assert_array_equal(infos["source"], np.arange(1, 8))
    np.testing.assert_array_equal(next_states.opponent_id, states.opponent_id)
    np.testing.assert_array_equal(rewards["blue_0"], np.arange(1, 8))
    assert set(env.scripted) == {"fsm", "aggressive", "stealthy", "impact", "cia_c", "cia_i", "cia_a"}


@pytest.mark.parametrize("reference_envs", [0, 1])
@pytest.mark.parametrize("resample_topologies", [False, True])
def test_blue_only_dispatch_and_reference_slots_survive_autoreset(
    cheap_native_envs, monkeypatch, reference_envs, resample_topologies
):
    from jaxborg.blue_only_env import BlueOnlyCC4Env

    monkeypatch.setattr(_Joint, "_translate_actions", lambda self, key, state, actions: actions)
    env = BlueOnlyCC4Env(GameVariant("blue_only", resilience_roles=True), reference_envs=reference_envs)
    keys = jax.random.split(jax.random.PRNGKey(1), 4)
    _, state = env.reset_batch(keys, jax.random.PRNGKey(2))
    expected = np.array([1] * (4 - reference_envs) + [0] * reference_envs)
    np.testing.assert_array_equal(state.opponent_id, expected)
    for tick in range(4):
        key = jax.random.PRNGKey(tick + 3) if resample_topologies else None
        outputs = []
        for action in (3, 7):
            actions = {"blue_0": jnp.zeros(4, jnp.int32), "red_0": jnp.full(4, action, jnp.int32)}
            outputs.append(env.step_batch(keys, state, actions, key))
        # Submitted policy actions cannot affect FSM, but must reach references.
        for action, output in zip((3, 7), outputs, strict=True):
            np.testing.assert_array_equal(output[4]["source"], np.where(expected == 1, 1, action))
            np.testing.assert_array_equal(output[1].opponent_id, expected)
            np.testing.assert_array_equal(output[1].supplemental, expected == 0)
            np.testing.assert_array_equal(output[3]["__all__"], tick % 2 == 1)
        state = outputs[0][1]


def test_population_adapter_dispatches_all_native_opponents_and_keeps_fsm_state(cheap_native_envs):
    env = _env((20, 20, 20, 20, 20))
    _, state = env.reset(jax.random.PRNGKey(1))
    for opponent_id in range(5):
        selected = state.replace(opponent_id=jnp.int32(opponent_id))
        obs, new, rewards, dones, info = env.step_env(
            jax.random.PRNGKey(2), selected, {"blue_0": jnp.int32(0), "red_0": jnp.int32(0)}
        )
        assert info["source"] == opponent_id
        assert new.state.knowledge == selected.state.knowledge + opponent_id
        assert new.opponent_id == opponent_id
        assert set(obs) == set(rewards) == {"blue_0", "red_0"}
        assert set(dones) == {"blue_0", "red_0", "__all__"}
        assert obs["blue_0"].shape == (2,)  # No opponent identity appended.
        np.testing.assert_array_equal(new.extras["host_resilience_role"], [1, 2, 3])
        np.testing.assert_array_equal(selected.state.host_resilience_role, selected.extras["host_resilience_role"])
        np.testing.assert_array_equal(new.state.host_resilience_role, new.extras["host_resilience_role"])


def test_population_alignment_preserves_roles_and_reward_config_for_fsm(cheap_native_envs, monkeypatch):
    reward = RewardConfig("shaping", 1, (1, 0, 0))

    def make_scripted(variant, **kwargs):
        assert variant.red_agent == "fsm"
        assert variant.resilience_roles
        assert kwargs["reward_config"] == reward
        return _Scripted(1)

    monkeypatch.setattr(cheap_native_envs, "make_jax_env", make_scripted)
    env = PopulationCC4Env(
        GameVariant("aligned_population", resilience_roles=True),
        OpponentPopulationSettings((50, 50, 0, 0, 0)),
        reward_config=reward,
    )
    _, states = env.reset_batch(jax.random.split(jax.random.PRNGKey(4), 16), jax.random.PRNGKey(5))
    assert set(np.asarray(states.opponent_id)) == {0, 1}
    np.testing.assert_array_equal(states.state.host_resilience_role, states.extras["host_resilience_role"])
    np.testing.assert_array_equal(states.state.host_resilience_role, np.tile([1, 2, 3], (16, 1)))


def test_population_reset_applies_only_scripted_reset_knowledge(cheap_native_envs):
    env = _env((50, 50, 0, 0, 0))
    _, states = env.reset_batch(jax.random.split(jax.random.PRNGKey(4), 16), jax.random.PRNGKey(5))
    assert set(np.asarray(states.opponent_id)) == {0, 1}
    np.testing.assert_array_equal(states.state.knowledge, jnp.where(states.opponent_id == 0, 7, -1))
    assert len(set(np.asarray(states.const))) == 16


@pytest.mark.parametrize("preserve", [False, True])
def test_population_identity_changes_only_on_reset_and_auxiliary_stays_learned(cheap_native_envs, preserve):
    env = _env((50, 50, 0, 0, 0), preserve)
    count = 24 if preserve else 16
    keys = jax.random.split(jax.random.PRNGKey(6), count)
    _, original = env.reset_batch(keys, jax.random.PRNGKey(7))
    actions = {"blue_0": jnp.zeros(count, jnp.int32), "red_0": jnp.zeros(count, jnp.int32)}
    _, next_state, _, dones, _ = env.step_batch(keys, original, actions, jax.random.PRNGKey(8))
    assert not np.any(dones["__all__"])
    np.testing.assert_array_equal(next_state.opponent_id, original.opponent_id)
    _, reset, _, dones, _ = env.step_batch(keys, next_state, actions, jax.random.PRNGKey(9))
    assert np.all(dones["__all__"])
    if preserve:
        np.testing.assert_array_equal(reset.opponent_id, original.opponent_id)
        np.testing.assert_array_equal(original.opponent_id[:16], [0] * 8 + [1] * 8)
    else:
        assert np.any(np.asarray(reset.opponent_id[:16]) != np.asarray(original.opponent_id[:16]))
    assert len(set(np.asarray(reset.const[:16]))) == 16
    if preserve:
        np.testing.assert_array_equal(original.opponent_id[16:], 0)
        np.testing.assert_array_equal(reset.opponent_id[16:], 0)
        assert len(set(np.asarray(reset.const[16:]))) == 8


def test_population_partial_reset_leaves_live_games_untouched(cheap_native_envs):
    env = _env()
    keys = jax.random.split(jax.random.PRNGKey(11), 4)
    _, states = env.reset_batch(keys, jax.random.PRNGKey(12))
    states = states.replace(state=states.state.replace(time=jnp.array([0, 1, 0, 1])))
    _, after, _, dones, _ = env.step_batch(
        keys, states, {"blue_0": jnp.zeros(4, jnp.int32), "red_0": jnp.zeros(4, jnp.int32)}, jax.random.PRNGKey(13)
    )
    np.testing.assert_array_equal(dones["__all__"], [False, True, False, True])
    np.testing.assert_array_equal(after.state.time, [1, 0, 1, 0])
    np.testing.assert_array_equal(after.opponent_id[::2], states.opponent_id[::2])
    np.testing.assert_array_equal(after.const[::2], states.const[::2])


@pytest.mark.parametrize("resample_topologies", [False, True])
@pytest.mark.parametrize("learned_count", [0, 4, 8, 12])
def test_preserved_quota_survives_asynchronous_resets(cheap_native_envs, resample_topologies, learned_count):
    learned = learned_count * 100 / 16
    env = _env((learned, (100 - learned) / 2, (100 - learned) / 2, 0, 0), True)
    count = 32 - learned_count
    keys = jax.random.split(jax.random.PRNGKey(31), count)
    _, states = env.reset_batch(keys, jax.random.PRNGKey(32))
    expected_learned = np.array([True] * learned_count + [False] * (16 - learned_count) + [True] * (16 - learned_count))
    np.testing.assert_array_equal(states.opponent_id == 0, expected_learned)
    np.testing.assert_array_equal(states.supplemental, np.arange(count) >= 16)
    # Stagger terminations so only alternate slots reset at each step.
    states = states.replace(state=states.state.replace(time=jnp.arange(count) % 2))
    actions = {name: jnp.zeros(count, jnp.int32) for name in (*env.blue_agents, *env.red_agents)}
    for index in range(4):
        before = states
        _, states, _, dones, _ = env.step_batch(
            keys, states, actions, jax.random.PRNGKey(33 + index) if resample_topologies else None
        )
        np.testing.assert_array_equal(states.opponent_id == 0, expected_learned)
        assert np.count_nonzero(np.asarray(states.opponent_id) == 0) == 16
        live = ~np.asarray(dones["__all__"])
        np.testing.assert_array_equal(states.opponent_id[live], before.opponent_id[live])
        np.testing.assert_array_equal(states.const[live], before.const[live])


def test_preserved_batch_rejects_wrong_allocation(cheap_native_envs):
    env = _env((50, 50, 0, 0, 0), True)
    with pytest.raises(ValueError, match="shortfall"):
        env.reset_batch(jax.random.split(jax.random.PRNGKey(1), 32), jax.random.PRNGKey(2))


def test_population_batch_traces_one_shared_simulator_step(cheap_native_envs, monkeypatch):
    calls = []
    original = _Joint.step_env

    def count_step(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_Joint, "step_env", count_step)
    env = _env((20, 20, 20, 20, 20))
    keys = jax.random.split(jax.random.PRNGKey(21), 5)
    _, state = env.reset_batch(keys, jax.random.PRNGKey(22))
    state = state.replace(opponent_id=jnp.arange(5, dtype=jnp.int32))
    actions = {name: jnp.zeros(5, jnp.int32) for name in (*env.blue_agents, *env.red_agents)}
    _, after, rewards, _, info = env.step_batch(keys, state, actions)
    np.testing.assert_array_equal(info["source"], np.arange(5))
    np.testing.assert_array_equal(rewards["blue_0"], np.arange(5))
    np.testing.assert_array_equal(after.state.knowledge, state.state.knowledge + np.arange(5))
    assert len(calls) == 1


def test_unconfigured_population_ids_keep_the_learned_fallback(cheap_native_envs, monkeypatch):
    original = _Joint.step_env

    def record_session_rule(self, *args, **kwargs):
        obs, state, rewards, dones, info = original(self, *args, **kwargs)
        return obs, state, rewards, dones, {**info, "primary": kwargs["red_primary_session_only"]}

    monkeypatch.setattr(_Joint, "step_env", record_session_rule)
    env = _env()  # Only the FSM branch is configured.
    key = jax.random.PRNGKey(24)
    _, state = env.reset(key)
    for opponent in (-1, 0, 1, 2, 3, 4, 9):
        _, _, _, _, info = env.step_env(
            key,
            state.replace(opponent_id=jnp.int32(opponent)),
            {"blue_0": jnp.int32(0), "red_0": jnp.int32(0)},
        )
        assert bool(info["primary"]) == (opponent != 1)


def test_population_cia_rejects_incompatible_topologies():
    with pytest.raises(ValueError, match="op-zone server candidates"):
        PopulationCC4Env(GameVariant("insufficient_roles"), OpponentPopulationSettings((0, 0, 100, 0, 0)))


@pytest.mark.parametrize("version,width", [(None, 210), (1, 402), (2, 450)])
@pytest.mark.parametrize("shaping", [False, True])
def test_production_population_reset_and_step_have_compatible_jax_branches(version, width, shaping):
    env = PopulationCC4Env(
        GameVariant(
            "trace_population",
            op_zone_servers=3,
            num_steps=2,
            cage4_enhanced_obs=version is not None,
            blue_observation_version=version or 2,
            resilience_roles=shaping,
        ),
        OpponentPopulationSettings((20, 20, 20, 20, 20)),
        training_mode=True,
        reward_config=RewardConfig("shaping" if shaping else "default"),
    )
    key = jax.random.PRNGKey(12)
    obs, state = jax.eval_shape(env.reset, key)
    actions = {name: jnp.int32(0) for name in env.agents}
    new_obs, new_state, rewards, dones, _ = jax.eval_shape(env.step_env, key, state, actions)
    assert set(new_obs) == set(obs) == set(rewards) == set(env.agents)
    assert obs["blue_0"].shape == new_obs["blue_0"].shape == (width,)
    assert (state.state.blue_ioc_memory is not None) is (version == 2)
    assert (new_state.state.blue_ioc_memory is not None) is (version == 2)
    assert new_state.opponent_id.shape == ()
    assert dones["__all__"].shape == ()


@pytest.mark.parametrize("enhanced", [False, True])
def test_production_population_batched_scan_traces_preserved_batches_and_reset(enhanced):
    env = PopulationCC4Env(
        GameVariant("trace_preserved_population", num_steps=2, cage4_enhanced_obs=enhanced),
        OpponentPopulationSettings((75, 25, 0, 0, 0), preserve_red_batch_size=True),
        primary_envs=4,
        training_mode=True,
    )
    keys = jax.random.split(jax.random.PRNGKey(15), 5)
    _, state = jax.eval_shape(env.reset_batch, keys, jax.random.PRNGKey(16))
    actions = {name: jnp.zeros(5, jnp.int32) for name in env.agents}
    obs, state, _, dones, _ = jax.eval_shape(env.step_batch, keys, state, actions, jax.random.PRNGKey(17))
    assert obs["blue_0"].shape == (5, 450 if enhanced else 210)
    assert (state.state.blue_ioc_memory is not None) is enhanced
    assert state.opponent_id.shape == (5,)
    assert dones["__all__"].shape == (5,)
