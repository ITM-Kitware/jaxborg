"""Session reassignment: transfers red sessions to the agent that owns the host's subnet.

Replicates CybORG's `different_subnet_agent_reassignment()` which ensures
each red session lives on the agent whose allowed_subnets includes the
host's subnet.
"""

import jax
import jax.numpy as jnp

from jaxborg.actions.pids import append_pid_to_row, first_valid_pid
from jaxborg.actions.red_common import recompute_scan_anchor_hosts, scan_sources, sync_scan_memory_fields
from jaxborg.actions.session_counts import effective_session_counts
from jaxborg.constants import (
    ABSTRACT_RANK_NONE,
    COMPROMISE_PRIVILEGED,
    COMPROMISE_USER,
    NUM_RED_AGENTS,
)
from jaxborg.scenarios.cc4.red_fsm import FSM_R, FSM_U
from jaxborg.state import SimulatorConst, SimulatorState


def _transfer_pids(state, outgoing, host_owner, incoming):
    """Merge only the occupied source rows that change hands, in source order.

    At each host there is at most one destination. That agent already has
    permission for the host, so its row can never be an outgoing row too.
    Carry just that owner's rows in the loop and read sources from the
    original state. This also keeps the loop small under vmap.
    """
    n_hosts = outgoing.shape[1]
    tables = (state.red_session_pids, state.red_session_abstract_pids, state.red_session_privileged_pids)
    owners = (jnp.maximum(host_owner, 0), jnp.arange(n_hosts))
    owner_rows = tuple(table[owners] for table in tables)
    # An active host with no owner still loses its disallowed sessions.
    pending = outgoing & (host_owner >= 0)

    def move_row(_, carry):
        remaining, rows = carry
        # Row-major order ensures lower source agents append first even
        # when several agents transfer sessions on the same host.
        index = jnp.argmax(remaining)
        src, host = index // n_hosts, index % n_hosts
        pids = state.red_session_pids[src, host]
        privileged = state.red_session_privileged_pids[src, host]
        # PID rows can have holes. Stop after the last occupied slot across
        # both input rows, preserving slot order and duplicate suppression.
        occupied = (pids >= 0) | (privileged >= 0)
        limit = jnp.max(jnp.where(occupied, jnp.arange(pids.size) + 1, 0))

        def move_slot(slot, current):
            # Reassigned sessions all become abstract on arrival.
            values = (pids[slot], pids[slot], privileged[slot])
            return tuple(
                jnp.where(pid >= 0, append_pid_to_row(row, pid), row) for row, pid in zip(current, values, strict=True)
            )

        merged = jax.lax.fori_loop(0, limit, move_slot, tuple(table[host] for table in rows))
        rows = tuple(table.at[host].set(row) for table, row in zip(rows, merged, strict=True))
        return remaining.at[src, host].set(False), rows

    _, owner_rows = jax.lax.fori_loop(0, jnp.sum(pending), move_row, (pending, owner_rows))
    return tuple(
        jnp.where(outgoing[..., None], -1, jnp.where(incoming[..., None], rows, table))
        for table, rows in zip(tables, owner_rows, strict=True)
    )


def _first_transferred_host(outgoing, incoming, ranks):
    """Choose session 0 by source agent first, then creation rank and host index."""
    first_source = jnp.argmax(outgoing, axis=0)
    first_per_agent = jnp.min(jnp.where(incoming, first_source, NUM_RED_AGENTS), axis=1)
    candidates = incoming & (first_source == first_per_agent[:, None])
    source_ranks = ranks[first_source, jnp.arange(outgoing.shape[1])]
    scores = jnp.where(candidates, source_ranks, ABSTRACT_RANK_NONE)
    first_host = jnp.where(
        jnp.min(scores, axis=1) < ABSTRACT_RANK_NONE,
        jnp.argmin(scores, axis=1),
        jnp.argmax(candidates, axis=1),
    )
    return jnp.where(jnp.any(incoming, axis=1), first_host, -1).astype(jnp.int32)


def reassign_cross_subnet_sessions(state: SimulatorState, const: SimulatorConst) -> SimulatorState:
    allowed = const.red_agent_subnets[:, const.host_subnet]
    host_owner = jnp.where(jnp.any(allowed, axis=0), jnp.argmax(allowed, axis=0), -1)
    session_counts = effective_session_counts(state)
    outgoing = (session_counts > 0) & ~allowed & const.host_active[None, :]
    reassigned_hosts = (jnp.arange(NUM_RED_AGENTS)[:, None] == host_owner) & jnp.any(outgoing, axis=0)

    # Counts, privilege and ranks are independent across hosts. Reduce all
    # sources once and apply the totals only to each host's chosen owner.
    def incoming_counts(counts):
        total = jnp.sum(jnp.where(outgoing, counts, 0), axis=0, dtype=counts.dtype)
        return jnp.where(reassigned_hosts, total, 0)

    red_session_count = jnp.where(outgoing, 0, session_counts) + incoming_counts(session_counts)
    moved_abstract = incoming_counts(state.red_abstract_session_count)
    red_abstract_session_count = jnp.where(outgoing, 0, state.red_abstract_session_count) + moved_abstract
    # The server's cumulative counter only grows, even when sessions move away.
    red_server_session_count = state.red_server_session_count + jnp.sum(moved_abstract, axis=1, dtype=jnp.int32)
    suspicious = state.red_suspicious_process_count
    red_suspicious_process_count = jnp.where(outgoing, 0, suspicious) + incoming_counts(suspicious)
    moved_privilege = jnp.max(jnp.where(outgoing, state.red_privilege, 0), axis=0)
    red_privilege = jnp.maximum(
        jnp.where(outgoing, 0, state.red_privilege), jnp.where(reassigned_hosts, moved_privilege, 0)
    )
    ranks = state.red_abstract_host_rank
    moved_ranks = jnp.min(jnp.where(outgoing, ranks, ABSTRACT_RANK_NONE), axis=0)
    red_abstract_host_rank = jnp.minimum(
        jnp.where(outgoing, ABSTRACT_RANK_NONE, ranks), jnp.where(reassigned_hosts, moved_ranks, ABSTRACT_RANK_NONE)
    )
    red_session_pids, red_session_abstract_pids, red_session_privileged_pids = _transfer_pids(
        state, outgoing, host_owner, reassigned_hosts
    )
    first_reassign_anchor = _first_transferred_host(outgoing, reassigned_hosts, ranks)
    red_discovered = state.red_discovered_hosts | reassigned_hosts

    red_sessions = red_session_count > 0
    newly_active = ~state.red_agent_active & jnp.any(red_sessions, axis=1)
    red_agent_active = state.red_agent_active | newly_active
    # Any host with an active red session must be discoverable by that red agent.
    red_discovered = red_discovered | red_sessions
    # Newly activated agents also discover their start host — CybORG pre-seeds
    # aspace.ip_address with the start host at reset, and it persists through
    # activation.  FsmRedCC4Env strips this from the FSM-visible discovery set.
    for r in range(NUM_RED_AGENTS):
        start_h = const.red_start_hosts[r]
        red_discovered = jnp.where(
            newly_active[r],
            red_discovered.at[r, start_h].set(True),
            red_discovered,
        )
    red_session_is_abstract = jnp.any(red_session_abstract_pids >= 0, axis=2) & red_sessions
    red_privilege = jnp.where(
        jnp.any(red_session_privileged_pids >= 0, axis=2),
        jnp.maximum(red_privilege, COMPROMISE_PRIVILEGED),
        jnp.where(red_sessions, jnp.maximum(red_privilege, COMPROMISE_USER), red_privilege),
    )

    host_compromised = state.host_compromised

    has_any_sessions_now = jnp.any(red_sessions, axis=1)
    current_fsm = state.fsm_host_states
    # CybORG's _process_new_observations assigns FSM state based on step:
    #   step 0 (newly activated agent): 'U' (or 'R' for privileged)
    #   step > 0 (already-active agent): 'K'
    # Only set FSM for hosts not yet tracked (fsm_host_entered=False);
    # already-tracked hosts keep their current state.
    not_yet_entered = ~state.fsm_host_entered
    # CybORG's step counter never resets — once an agent has acted (step > 0),
    # all subsequently observed hosts enter as 'K', even after deactivation and
    # reactivation.  Distinguish first-time activation (no prior FSM entries →
    # step 0 → U/R) from reactivation (prior entries exist → step > 0 → K).
    has_been_active_before = jnp.any(state.fsm_host_entered, axis=1)  # (NUM_RED_AGENTS,)
    is_first_activation = (newly_active & ~has_been_active_before)[:, None]
    privileged_session = reassigned_hosts & (red_privilege >= COMPROMISE_PRIVILEGED)
    # First-time activated agents: hosts enter as U/R (CybORG step 0 behavior)
    fsm_with_sessions = jnp.where(
        reassigned_hosts & not_yet_entered & is_first_activation,
        jnp.where(privileged_session, jnp.int32(FSM_R), jnp.int32(FSM_U)),
        current_fsm,
    )
    # Already-active or reactivated agents: hosts enter as K (CybORG step > 0).
    # FSM_K is the default, so no explicit state change needed — just
    # fsm_host_entered must be set (handled below).
    red_scan_anchor_host = recompute_scan_anchor_hosts(
        state.red_scan_anchor_host,
        red_sessions,
        red_session_is_abstract,
        const.host_active,
        red_abstract_host_rank,
    )
    # Override anchor for newly activated agents: use the first host transferred
    # during reassignment.  This matches CybORG's add_session order where the
    # first session from the lowest-numbered source agent becomes ident=0.
    # The rank-based fallback in recompute_scan_anchor_hosts can pick the wrong
    # host when sessions from different source agents have incomparable ranks
    # (e.g. source 0's next_rank=3, source 4's next_rank=0 — the lower-numbered
    # source should win regardless of rank values).  first_reassign_anchor tracks
    # exactly which host CybORG would assign ident=0 to.
    for r in range(NUM_RED_AGENTS):
        override = first_reassign_anchor[r]
        override_idx = jnp.clip(override, 0, red_sessions.shape[1] - 1)
        has_valid_override = newly_active[r] & (override >= 0) & red_sessions[r, override_idx]
        red_scan_anchor_host = jnp.where(
            has_valid_override,
            red_scan_anchor_host.at[r].set(override),
            red_scan_anchor_host,
        )

    # Set red_primary_pid for newly activated agents so the post-step
    # apply_red_session_check sees a valid primary and doesn't re-sample.
    # CybORG's add_session assigns ident=0 to the first session, and
    # RedSessionCheck.execute sees session 0 exists → no RNG consumed.
    red_primary_pid = state.red_primary_pid
    red_primary_is_abstract = state.red_primary_is_abstract
    for r in range(NUM_RED_AGENTS):
        anchor_h = red_scan_anchor_host[r]
        anchor_h_idx = jnp.clip(anchor_h, 0, red_session_pids.shape[1] - 1)
        pid_at_anchor = first_valid_pid(red_session_pids[r, anchor_h_idx])
        is_abstract_at_anchor = jnp.any(red_session_abstract_pids[r, anchor_h_idx] >= 0)
        red_primary_pid = jnp.where(
            newly_active[r] & (anchor_h >= 0) & (pid_at_anchor >= 0),
            red_primary_pid.at[r].set(pid_at_anchor),
            red_primary_pid,
        )
        red_primary_is_abstract = jnp.where(
            newly_active[r] & (anchor_h >= 0),
            red_primary_is_abstract.at[r].set(is_abstract_at_anchor),
            red_primary_is_abstract,
        )

    full_clear = (~has_any_sessions_now)[:, None]
    source_matrix = scan_sources(state)
    scan_synced = sync_scan_memory_fields(
        state.replace(
            red_sessions=red_sessions,
            red_session_is_abstract=red_session_is_abstract,
        ),
        const,
        source_matrix=source_matrix,
    )
    red_scanned_hosts = jnp.where(full_clear, False, scan_synced.red_scanned_hosts)
    red_scanned_source_hosts = jnp.where(full_clear[:, :, None], False, scan_synced.red_scanned_source_hosts)
    red_scanned_ports = jnp.where(full_clear[:, :, None], False, scan_synced.red_scanned_ports)
    red_scan_source_pid = jnp.where(full_clear, jnp.int32(-1), scan_synced.red_scan_source_pid)
    host_suspicious_process = jnp.any(red_suspicious_process_count > 0, axis=0)

    # Deactivate agents that lost all sessions (CybORG line 901-902).
    # Agent 0 stays active (initial agent, never deactivated in CC4).
    has_sessions_after = jnp.any(red_sessions, axis=1)
    lost_all = red_agent_active & ~has_sessions_after
    red_agent_active = red_agent_active & ~lost_all
    red_agent_active = red_agent_active.at[0].set(True)
    # NOTE: Do NOT clear red_discovered for deactivated agents.
    # CybORG's aspace.ip_address retains known IPs across deactivation/
    # re-activation cycles, so discovery must persist too.

    # Mark reassigned hosts as entered in the FSM — CybORG's FSM agent
    # will observe these hosts in its next observation and add them to
    # host_states.  Also preserve existing entries.
    fsm_host_entered = state.fsm_host_entered | reassigned_hosts

    return state.replace(
        red_sessions=red_sessions,
        red_session_count=red_session_count,
        red_abstract_session_count=red_abstract_session_count,
        red_server_session_count=red_server_session_count,
        red_session_pids=red_session_pids,
        red_session_abstract_pids=red_session_abstract_pids,
        red_session_privileged_pids=red_session_privileged_pids,
        red_suspicious_process_count=red_suspicious_process_count,
        red_privilege=red_privilege,
        red_discovered_hosts=red_discovered,
        red_scanned_hosts=red_scanned_hosts,
        red_scanned_source_hosts=red_scanned_source_hosts,
        red_scanned_ports=red_scanned_ports,
        red_scan_source_pid=red_scan_source_pid,
        red_scan_anchor_host=red_scan_anchor_host,
        red_primary_pid=red_primary_pid,
        red_primary_is_abstract=red_primary_is_abstract,
        host_compromised=host_compromised,
        host_suspicious_process=host_suspicious_process,
        fsm_host_states=fsm_with_sessions,
        fsm_host_entered=fsm_host_entered,
        red_session_is_abstract=red_session_is_abstract,
        red_abstract_host_rank=red_abstract_host_rank,
        red_pending_source_host=state.red_pending_source_host,
        red_agent_active=red_agent_active,
    )
