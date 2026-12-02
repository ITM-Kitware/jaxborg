from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from CybORG.Shared.BlueRewardMachine import BlueRewardMachine
from CybORG.Simulator.Actions.AbstractActions.Impact import Impact
from CybORG.Simulator.Actions.GreenActions import GreenAccessService, GreenLocalWork

from jaxborg.actions.encoding import BLUE_RESTORE_START, BLUE_SLEEP, RED_SLEEP
from jaxborg.constants import GLOBAL_MAX_HOSTS, SUBNET_IDS
from jaxborg.evaluation.jax_env_factory import make_jax_env, make_joint_jax_env
from jaxborg.evaluation.jax_scripted_red import _scripted_variant
from jaxborg.recipe import eval_variant, train_variant
from jaxborg.reward_config import RewardConfig
from jaxborg.rewards import compute_reward_breakdown
from jaxborg.scenarios.cc4.cyborg_rewards import CiaHostRewardMachine
from jaxborg.scenarios.cc4.game_variants import CC4_STOCK, CIA_RESILIENCE, VARIANTS
from jaxborg.scenarios.cc4.topology_numpy import _build_phase_rewards
from jaxborg.scenarios.cc4.topology_roles import ROLE_AUTH, ROLE_DB, ROLE_WEB
from jaxborg.state import create_initial_const, create_initial_state


@pytest.mark.parametrize("cap", [None, 0, 0.5, 1, 2])
@pytest.mark.parametrize(
    "phase,zone,weights", [(0, "A", (-1, -1, -1)), (1, "A", (-10, 0, -10)), (2, "B", (-10, 0, -10))]
)
@pytest.mark.parametrize("amplify", [1, 3])
def test_host_cap_preserves_other_hosts_zero_weights_costs_and_cia(cap, phase, zone, weights, amplify):
    const = create_initial_const()
    const = const.replace(
        host_active=const.host_active.at[:4].set(True),
        host_subnet=jnp.full_like(const.host_subnet, SUBNET_IDS[f"OPERATIONAL_ZONE_{zone}"]),
        phase_rewards=jnp.asarray(_build_phase_rewards()) * amplify,
    )
    state = create_initial_state()
    state = state.replace(
        mission_phase=jnp.int32(phase),
        host_resilience_role=state.host_resilience_role.at[:5].set(
            jnp.array([ROLE_AUTH, ROLE_DB, ROLE_WEB, 0, ROLE_AUTH])
        ),
        ot_service_stopped=state.ot_service_stopped.at[0].set(True),
    )
    # Three tagged hosts, one untagged host, and one inactive host.
    events = jnp.arange(GLOBAL_MAX_HOSTS) < 5
    result = compute_reward_breakdown(
        state,
        const,
        events,
        events,
        events,
        blue_actions=jnp.array([BLUE_RESTORE_START]),
        reward_config=RewardConfig("shaping", 2, (1, 0, 0)),
        cia_host_penalty_cap=cap,
    )
    expected = []
    for weight in weights:
        stock_weight = weight * amplify
        tagged_weight = stock_weight if cap is None else max(stock_weight, -cap)
        expected.append(3 * tagged_weight + stock_weight)
    np.testing.assert_allclose([result.lwf_reward, result.asf_reward, result.ria_reward], expected)
    assert float(result.action_cost) == -1
    assert float(result.default_reward) == sum(expected) - 1
    assert float(result.cia_reward) == -20
    assert float(result.total) == sum(expected) - 21
    np.testing.assert_array_equal([result.lwf_count, result.asf_count, result.ria_count], [4, 4, 4])


def test_cap_follows_episode_roles_under_jit_vmap():
    const = create_initial_const()
    const = const.replace(
        host_active=const.host_active.at[:2].set(True),
        host_subnet=jnp.full_like(const.host_subnet, SUBNET_IDS["OPERATIONAL_ZONE_A"]),
        phase_rewards=jnp.asarray(_build_phase_rewards()),
    )
    state = create_initial_state().replace(mission_phase=jnp.int32(1))
    events = jnp.arange(GLOBAL_MAX_HOSTS) == 0
    empty = jnp.zeros_like(events)
    roles = jnp.stack([state.host_resilience_role.at[i].set(ROLE_AUTH) for i in (0, 1)])

    @jax.jit
    @jax.vmap
    def score(role_map):
        return compute_reward_breakdown(
            state.replace(host_resilience_role=role_map), const, events, empty, empty, cia_host_penalty_cap=1
        ).default_reward

    np.testing.assert_array_equal(score(roles), [-1, -10])


@pytest.mark.parametrize("name", list(VARIANTS))
def test_all_variant_defaults_preserve_original_weights(name):
    recipe = {"train": {"variant": name}}
    assert train_variant(recipe).cia_host_penalty_cap is None
    assert eval_variant(recipe).cia_host_penalty_cap is None
    assert VARIANTS[name].is_stock_contract


@pytest.mark.parametrize("red", ["fsm", "cia_c", "cia_i", "cia_a"])
@pytest.mark.parametrize("cap", [None, 0, 0.5, 1, 2])
def test_recipe_cap_survives_evaluation_red_selection_and_sidecar(tmp_path, red, cap):
    from jaxborg.checkpoint import read_sidecar, write_sidecar

    recipe = {
        "train": {"variant": "cia_resilience", "variant_overrides": {"cia_host_penalty_cap": cap}},
        "eval": {"red": red},
    }
    write_sidecar(tmp_path / "recipe_model.yaml", recipe, seed=7, total_steps=10, backend="jax")
    restored = read_sidecar(tmp_path / "model.safetensors")
    assert train_variant(restored).cia_host_penalty_cap == cap
    variant = eval_variant(restored)
    assert variant.cia_host_penalty_cap == cap
    assert _scripted_variant(variant, red).cia_host_penalty_cap == cap
    assert variant.is_stock_contract == (cap is None)


@pytest.mark.parametrize("cap", [-1, float("inf"), float("nan"), True, "low", "1", []])
def test_invalid_caps_rejected(cap):
    with pytest.raises(ValueError, match="cia_host_penalty_cap"):
        train_variant({"train": {"variant_overrides": {"cia_host_penalty_cap": cap}}})


@pytest.mark.parametrize("factory", [make_jax_env, make_joint_jax_env])
@pytest.mark.parametrize("cap,expected", [(None, -10), (1, -1), (0.5, -0.5)])
def test_env_transition_uses_configured_cap(monkeypatch, jax_const, factory, cap, expected):
    import jaxborg.env as module

    env = factory(replace(CIA_RESILIENCE, cia_host_penalty_cap=cap))._env
    monkeypatch.setattr(env, "get_obs", lambda _: {})
    _, state = env._reset_from_const(jax_const, jax.random.PRNGKey(2))
    host = int(jnp.argmax(state.state.host_resilience_role == ROLE_AUTH))
    zone = int(jax_const.host_subnet[host])
    phase = 1 if zone == SUBNET_IDS["OPERATIONAL_ZONE_A"] else 2
    state = state.replace(state=state.state.replace(time=jax_const.phase_boundaries[phase]))
    impact = jnp.arange(GLOBAL_MAX_HOSTS) == host
    monkeypatch.setattr(module, "apply_all_actions", lambda s, *args, **kwargs: s.replace(red_impact_attempted=impact))
    actions = {a: jnp.int32(BLUE_SLEEP) for a in env.blue_agents} | {a: jnp.int32(RED_SLEEP) for a in env.red_agents}
    _, _, rewards, _, info = env.step_env.__wrapped__(env, jax.random.PRNGKey(3), state, actions)
    assert float(info["reward_default"]) == expected
    assert float(rewards["blue_0"]) == expected
    assert float(rewards["red_0"]) == -expected


def test_stock_variant_does_not_cap_reporting_only_roles():
    env = make_joint_jax_env(replace(CC4_STOCK, cia_host_penalty_cap=1))
    assert env._env.cia_host_penalty_cap is None


@pytest.mark.parametrize("cap", [None, 1])
def test_native_scripted_evaluation_preserves_cap_and_default_role_rules(monkeypatch, tmp_path, cap):
    from jaxborg.evaluation import scripted_red

    model = tmp_path / "model.safetensors"
    model.write_bytes(b"placeholder")
    recipe = {"train": {"variant": "cia_resilience", "variant_overrides": {"cia_host_penalty_cap": cap}}}
    monkeypatch.setattr(scripted_red, "_load_trained_blue_contract", lambda *args: (recipe, {}))
    monkeypatch.setattr(scripted_red, "_git_commit", lambda: "test")
    variants = []

    def evaluate(*args, variant, **kwargs):
        variants.append(variant)
        return [-1.0], [42]

    scripted_red.evaluate_scripted_reds(model, seeds=[42], cell_evaluator=evaluate)
    assert [v.cia_host_penalty_cap for v in variants] == [cap] * 4
    assert [v.resilience_roles for v in variants] == [cap is not None, True, True, True]


@pytest.mark.parametrize("cap", [0, 0.5, 1, 2])
@pytest.mark.parametrize("phase,weight", [(0, -1), (1, -10), (2, -1)])
def test_native_cap_matches_event_semantics(cap, phase, weight):
    actions = {}
    observations = {}
    sessions = {}
    for tag, hostname in (("tagged", "auth"), ("other", "other")):
        red = f"red_{tag}"
        lwf, asf = f"green_lwf_{tag}", f"green_asf_{tag}"
        actions[red] = [Impact(hostname, session=0, agent=red)]
        actions[lwf] = [GreenLocalWork(lwf, 0, hostname)]
        actions[asf] = [GreenAccessService(asf, 0, hostname, [], 0)]
    for agent in actions:
        observations[agent] = SimpleNamespace(observations=[SimpleNamespace(data={"success": agent.startswith("red")})])
        sessions[agent] = {0: SimpleNamespace(ident=0, active=True)}
    state = SimpleNamespace(
        mission_phase=phase,
        ip_addresses={host: host for host in ("auth", "other")},
        hostname_subnet_map={host: SimpleNamespace(value="operational_zone_a_subnet") for host in ("auth", "other")},
        sessions=sessions,
    )
    scorer = CiaHostRewardMachine("", {"auth": ROLE_AUTH}, cap)
    asf_weight = 0 if phase == 1 else -1
    expected = 2 * (weight + max(weight, -cap)) + asf_weight + max(asf_weight, -cap)
    assert scorer.calculate_reward({}, actions, observations, False, state) == expected
    # No reward event when Red fails or Green succeeds, even for tagged hosts.
    for agent in actions:
        observations[agent].observations[0].data["success"] = not agent.startswith("red")
    assert scorer.calculate_reward({}, actions, observations, False, state) == 0


def test_native_reset_refreshes_roles_and_can_restore_default_weights():
    from CybORG.Agents.Wrappers import EnterpriseMAE

    from jaxborg.evaluation.cyborg_env_factory import make_cyborg_env, reset_cyborg_env

    capped = replace(CIA_RESILIENCE, cia_host_penalty_cap=1)
    env = make_cyborg_env(capped, seed=42, wrapper_class=EnterpriseMAE)
    for seed in (42, 43):
        reset = reset_cyborg_env(env, capped, ep_seed=seed)
        calculators = env.unwrapped.environment_controller.team_reward_calculators["Blue"]
        scorer = next(c for c in calculators.values() if isinstance(c, BlueRewardMachine))
        assert isinstance(scorer, CiaHostRewardMachine)
        assert scorer.cia_hosts == set(reset.role_map)
        assert scorer.penalty_cap == 1
    reset_cyborg_env(env, CIA_RESILIENCE, ep_seed=44)
    assert all(not isinstance(c, CiaHostRewardMachine) for c in calculators.values())
