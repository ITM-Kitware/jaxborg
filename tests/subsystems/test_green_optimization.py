"""Ordering and sampling contracts for batched green actions."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxborg.actions.green import (
    _CYBORG_GENERATION_SUBNET_ORDER,
    _find_phishing_red_agent,
    _phishing_host_order,
)
from jaxborg.actions.green_vmap import (
    GREEN_ACCESS_SERVICE,
    GREEN_LOCAL_WORK,
    MAX_PHISHING_PER_STEP,
    _servers_by_subnet,
    _servers_for_host,
    apply_green_agents_vmapped,
)
from jaxborg.actions.rng import indexed_rng_impls
from jaxborg.constants import (
    GLOBAL_MAX_HOSTS,
    MAX_SERVER_HOSTS,
    MAX_USER_HOSTS,
    MISSION_PHASES,
    NUM_SUBNETS,
    SUBNET_IDS,
)
from jaxborg.reward_config import RewardConfig
from jaxborg.rewards import ASF, compute_reward_breakdown
from jaxborg.scenarios.cc4.topology_roles import ROLE_AUTH, ROLE_DB, ROLE_WEB
from jaxborg.state import create_initial_const, create_initial_state


def test_server_lists_match_per_host_filter_in_every_phase():
    hosts = np.arange(GLOBAL_MAX_HOSTS)
    subnets = hosts % NUM_SUBNETS
    active = hosts % 5 != 0
    # Subnet 0 is empty, 1 has a single server, and the rest have multiple.
    servers = ((subnets > 1) & (hosts % 2 == 0)) | (hosts == 1)
    allowed = np.zeros((MISSION_PHASES, NUM_SUBNETS, NUM_SUBNETS), dtype=bool)
    allowed[1] = np.triu(np.ones_like(allowed[1]), 1)
    allowed[2] = True
    const = create_initial_const().replace(
        host_active=jnp.asarray(active),
        host_subnet=jnp.asarray(subnets),
        host_is_server=jnp.asarray(servers),
        allowed_subnet_pairs=jnp.asarray(allowed),
    )

    def lists_for_phase(phase):
        table = _servers_by_subnet(const, phase)
        return jax.vmap(lambda h: _servers_for_host(const, h, table))(jnp.asarray(hosts))

    actual, counts = jax.vmap(lists_for_phase)(jnp.arange(MISSION_PHASES))
    expected = np.full(actual.shape, GLOBAL_MAX_HOSTS)
    for phase in range(MISSION_PHASES):
        for h, src in enumerate(subnets):
            reachable = allowed[phase, src, subnets] | (subnets == src)
            indices = hosts[active & servers & reachable & (hosts != h)]
            expected[phase, h, : len(indices)] = indices
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(counts, (expected < GLOBAL_MAX_HOSTS).sum(axis=2))


def test_access_scores_follow_phase_and_live_blocks_on_the_same_topology():
    # Host 0 can reach only itself in phase 0, and also host 1 in phase 1.
    # A blocked attempt costs the source subnet's two points. A stopped
    # database service contributes a separate, nonzero availability penalty.
    const = create_initial_const()
    const = const.replace(
        host_active=const.host_active.at[:3].set(True),
        host_is_server=const.host_is_server.at[:3].set(True),
        host_subnet=const.host_subnet.at[:3].set(jnp.arange(3)),
        green_agent_active=const.green_agent_active.at[0].set(True),
        green_agent_host=const.green_agent_host.at[0].set(0),
        num_green_agents=jnp.int32(1),
        allowed_subnet_pairs=const.allowed_subnet_pairs.at[1, 0, 1].set(True),
        phase_rewards=const.phase_rewards.at[:, 0, ASF].set(-2).at[:, 1, ASF].set(-5),
    )
    state = create_initial_state()
    state = state.replace(
        host_resilience_role=state.host_resilience_role.at[:3].set(jnp.array([ROLE_AUTH, ROLE_DB, ROLE_WEB])),
        ot_service_stopped=state.ot_service_stopped.at[1].set(True),
    )

    def green(key, time, host_idx, field_idx, int_range):
        if int_range is not None:
            return jnp.int32(GREEN_ACCESS_SERVICE if field_idx == 0 else 0)
        return jnp.float32(0.5)

    def score(phase, forward, reverse):
        blocks = state.blocked_zones.at[0, 1].set(forward).at[1, 0].set(reverse)
        before = state.replace(mission_phase=phase, blocked_zones=blocks)
        after = apply_green_agents_vmapped(before, const, jax.random.PRNGKey(0))
        reward = compute_reward_breakdown(
            after,
            const,
            after.red_impact_attempted,
            after.green_lwf_this_step,
            after.green_asf_this_step,
            reward_config=RewardConfig(name="shaping", scale=3, weights=(0, 0, 1)),
        )
        return reward.default_reward, reward.total

    with indexed_rng_impls(green=green):
        default, shaped = jax.jit(jax.vmap(score))(
            jnp.array([0, 1, 1, 1]),
            jnp.array([True, False, True, False]),
            jnp.array([False, False, False, True]),
        )
    np.testing.assert_array_equal(default, [0, 0, -2, -2])
    np.testing.assert_array_equal(shaped, [-30, -30, -32, -32])


def test_registration_ranks_keep_slot_limits_and_last_assignment():
    hosts = np.arange(GLOBAL_MAX_HOSTS)
    subnets = hosts % NUM_SUBNETS
    active = hosts % 11 != 0
    # Deliberately include overlapping roles, gaps and more than a full group.
    routers, users, servers = hosts % 4 == 0, hosts % 7 != 0, hosts % 2 == 0
    const = create_initial_const().replace(
        host_subnet=jnp.asarray(subnets),
        host_active=jnp.asarray(active),
        host_is_router=jnp.asarray(routers),
        host_is_user=jnp.asarray(users),
        host_is_server=jnp.asarray(servers),
    )
    expected = np.full(GLOBAL_MAX_HOSTS, 2 * GLOBAL_MAX_HOSTS)
    rank = 0
    for sid in _CYBORG_GENERATION_SUBNET_ORDER:
        roles = [(routers, 1), (users, MAX_USER_HOSTS), (servers, MAX_SERVER_HOSTS)]
        if sid == SUBNET_IDS["INTERNET"]:
            roles = [(active, 1)]
        for role, limit in roles:
            for h in hosts[active & (subnets == sid) & role][:limit]:
                expected[h] = rank
                rank += 1
    ranks, order = _phishing_host_order(const)
    np.testing.assert_array_equal(ranks, expected)
    np.testing.assert_array_equal(order, np.argsort(expected, kind="stable"))


def test_phishing_picks_same_host_then_agent_order_with_identical_draws():
    state = create_initial_state()
    const = create_initial_const()
    const = const.replace(
        host_active=jnp.arange(GLOBAL_MAX_HOSTS) < 5,
        host_is_user=jnp.arange(GLOBAL_MAX_HOSTS) < 5,
        host_subnet=const.host_subnet.at[:5].set(jnp.array([2, 0, 0, 0, 1])),
    )
    # Registration order is host 1, host 2, host 3, host 0, host 4.
    sessions = state.red_sessions.at[jnp.array([5, 0, 3, 2, 4]), jnp.array([1, 2, 2, 0, 5])].set(True)
    keys = jax.random.split(jax.random.PRNGKey(71), 32)
    host_order = _phishing_host_order(const)

    def pick(target, sessions, key):
        return _find_phishing_red_agent(state.replace(red_sessions=sessions), const, target, key, host_order=host_order)

    expected = jnp.array([5, 0, 3, 2])
    draws = jax.vmap(lambda k: jax.random.randint(k, (), 0, len(expected)))(keys)
    np.testing.assert_array_equal(jax.vmap(lambda k: pick(4, sessions, k))(keys), expected[draws])
    assert pick(3, sessions, keys[0]) == 0  # First agent on the last same-subnet host.
    assert pick(4, state.red_sessions, keys[0]) == -1


def test_batched_indexed_events_preserve_registration_order_and_cap():
    state = create_initial_state()
    hosts = jnp.arange(GLOBAL_MAX_HOSTS)
    const = create_initial_const().replace(
        host_active=hosts <= 10,
        host_is_user=hosts <= 10,
        green_agent_host=jnp.where(hosts < 10, 9 - hosts, -1),
        green_agent_active=hosts < 10,
        num_green_agents=jnp.int32(10),
    )
    state = state.replace(
        host_services=state.host_services.at[:, 0].set(True),
        red_sessions=state.red_sessions.at[2, 10].set(True),
        red_session_count=state.red_session_count.at[2, 10].set(1),
    )

    def green(key, time, host_idx, field_idx, int_range):
        if int_range is not None:
            return jnp.int32(GREEN_LOCAL_WORK if field_idx == 0 else 0)
        return jnp.where((field_idx == 4) & (host_idx < time), 0.0, 0.5)

    def step(state, const, n):
        updated = apply_green_agents_vmapped(state.replace(time=n), const, jax.random.PRNGKey(6))
        return updated.red_sessions[2, :10], updated.red_abstract_host_rank[2, :10]

    events = jnp.array([0, 2, 10])
    with indexed_rng_impls(green=green):
        sessions, ranks = jax.jit(jax.vmap(step, in_axes=(None, None, 0)))(state, const, events)
    for n, row, rank in zip(events.tolist(), np.asarray(sessions), np.asarray(ranks), strict=True):
        chosen = np.arange(n)[::-1][:MAX_PHISHING_PER_STEP]
        np.testing.assert_array_equal(np.flatnonzero(row), chosen[::-1])
        np.testing.assert_array_equal(rank[chosen], np.arange(len(chosen)))
