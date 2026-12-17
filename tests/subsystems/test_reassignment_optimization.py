"""Regression cases for batched Red session reassignment."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxborg.constants import ABSTRACT_RANK_NONE, COMPROMISE_PRIVILEGED, MAX_TRACKED_SESSION_PIDS
from jaxborg.reassignment import reassign_cross_subnet_sessions
from jaxborg.scenarios.cc4.red_fsm import FSM_R, FSM_U
from jaxborg.state import create_initial_const, create_initial_state


def _topology():
    const = create_initial_const()
    # Agents 2 and 5 both own subnet 0. Agent 4 owns subnet 1. Subnet 2
    # has no owner. Host 8 is inactive even though subnet 0 has an owner.
    return const.replace(
        host_active=const.host_active.at[:8].set(True),
        host_subnet=const.host_subnet.at[4:7].set(1).at[7].set(2),
        red_agent_subnets=const.red_agent_subnets.at[2, 0].set(True).at[5, 0].set(True).at[4, 1].set(True),
    )


def test_multiple_sources_merge_into_existing_pid_rows_in_source_then_slot_order():
    state = create_initial_state()
    pids = state.red_session_pids.at[2, 0, :4].set(jnp.array([70, -1, 71, 99]))
    pids = pids.at[0, 0, :5].set(jnp.array([41, -1, 77, 41, 28]))
    pids = pids.at[1, 0, 0].set(28).at[1, 0, -1].set(58)
    pids = pids.at[3, 0, 0].set(63).at[5, 0, 0].set(19)
    # The destination abstract row has one hole. A pre-existing duplicate
    # must not use it up, and overflow must not displace an existing PID.
    full = jnp.arange(MAX_TRACKED_SESSION_PIDS, dtype=jnp.int32) + 100
    abstract = state.red_session_abstract_pids.at[2, 0].set(full.at[0].set(41).at[1].set(-1))
    abstract = abstract.at[0, 0, 0].set(28)
    privileged = state.red_session_privileged_pids.at[2, 0, 0].set(70).at[3, 0, -1].set(63)
    counts = state.red_session_count.at[:, 0].set(jnp.array([4, 2, 3, 1, 0, 1]))
    state = state.replace(
        red_session_count=counts,
        red_sessions=counts > 0,
        red_session_pids=pids,
        red_session_abstract_pids=abstract,
        red_session_privileged_pids=privileged,
        red_abstract_session_count=state.red_abstract_session_count.at[:, 0].set(jnp.array([1, 2, 1, 0, 0, 0])),
        red_suspicious_process_count=state.red_suspicious_process_count.at[1, 0].set(3).at[3, 0].set(1),
        red_server_session_count=state.red_server_session_count.at[0].set(7).at[2].set(8),
        red_abstract_host_rank=state.red_abstract_host_rank.at[2, 0].set(7).at[3, 0].set(2),
    )

    result = reassign_cross_subnet_sessions(state, _topology())

    np.testing.assert_array_equal(result.red_session_count[:, 0], [0, 0, 10, 0, 0, 1])
    np.testing.assert_array_equal(result.red_abstract_session_count[:, 0], [0, 0, 4, 0, 0, 0])
    np.testing.assert_array_equal(result.red_server_session_count, [7, 0, 11, 0, 0, 0])
    np.testing.assert_array_equal(result.red_suspicious_process_count[:, 0], [0, 0, 4, 0, 0, 0])
    assert result.host_suspicious_process[0]
    assert result.red_privilege[2, 0] == COMPROMISE_PRIVILEGED
    assert result.red_abstract_host_rank[2, 0] == 2
    assert result.red_abstract_host_rank[3, 0] == ABSTRACT_RANK_NONE
    expected = state.red_session_pids[2, 0].at[:8].set(jnp.array([70, 41, 71, 99, 77, 28, 58, 63]))
    np.testing.assert_array_equal(result.red_session_pids[2, 0], expected)
    np.testing.assert_array_equal(result.red_session_abstract_pids[2, 0], full.at[0].set(41).at[1].set(77))
    np.testing.assert_array_equal(result.red_session_privileged_pids[2, 0], privileged[2, 0].at[1].set(63))
    for table in (result.red_session_pids, result.red_session_abstract_pids, result.red_session_privileged_pids):
        np.testing.assert_array_equal(table[jnp.array([0, 1, 3]), 0], -1)
    np.testing.assert_array_equal(result.red_session_pids[5, 0], pids[5, 0])


def test_vmapped_activation_uses_first_source_then_rank_and_handles_empty_lane():
    state = create_initial_state()
    # For agent 2, agent 0 transfers host 3 before host 2 by rank.
    # Agent 1 has an earlier rank but transfers later. Agent 4 receives
    # only unranked hosts and must pick the lower host index.
    sources = jnp.array([0, 0, 1, 1, 1])
    hosts = jnp.array([2, 3, 0, 5, 6])
    counts = state.red_session_count.at[sources, hosts].set(1)
    moving = state.replace(
        red_session_count=counts,
        red_sessions=counts > 0,
        red_agent_active=state.red_agent_active.at[1].set(True),
        red_abstract_host_rank=state.red_abstract_host_rank.at[0, 2].set(9).at[0, 3].set(8).at[1, 0].set(0),
        red_session_pids=state.red_session_pids.at[sources, hosts, 0].set(jnp.array([21, 22, 23, 24, 25])),
        red_session_privileged_pids=state.red_session_privileged_pids.at[0, 3, 0].set(22),
    )
    batch = jax.tree.map(lambda a, b: jnp.stack([a, b]), moving, state)
    result = jax.jit(jax.vmap(reassign_cross_subnet_sessions, in_axes=(0, None)))(batch, _topology())

    np.testing.assert_array_equal(result.red_agent_active[0], [True, False, True, False, True, False])
    np.testing.assert_array_equal(result.red_scan_anchor_host[0], [-1, -1, 3, -1, 5, -1])
    np.testing.assert_array_equal(result.red_primary_pid[0], [-1, -1, 22, -1, 24, -1])
    assert result.fsm_host_states[0, 2, 3] == FSM_R
    assert result.fsm_host_states[0, 4, 5] == FSM_U
    np.testing.assert_array_equal(result.red_session_pids[1], state.red_session_pids)
    np.testing.assert_array_equal(result.red_primary_pid[1], state.red_primary_pid)
    np.testing.assert_array_equal(result.red_agent_active[1], [True, False, False, False, False, False])


def test_unowned_active_host_drops_sessions_but_inactive_host_is_untouched():
    state = create_initial_state()
    counts = state.red_session_count.at[3, 7:9].set(1)
    pids = state.red_session_pids.at[3, 7, 0].set(801).at[3, 8, 0].set(802)
    state = state.replace(
        red_session_count=counts,
        red_sessions=counts > 0,
        red_session_pids=pids,
        red_session_abstract_pids=pids,
        red_session_privileged_pids=pids,
    )
    result = reassign_cross_subnet_sessions(state, _topology())
    assert not jnp.any(result.red_sessions[:, 7])
    np.testing.assert_array_equal(result.red_session_count[:, 8], counts[:, 8])
    for table in (result.red_session_pids, result.red_session_abstract_pids, result.red_session_privileged_pids):
        np.testing.assert_array_equal(table[:, 7], -1)
        np.testing.assert_array_equal(table[:, 8], pids[:, 8])
