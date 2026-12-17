import jax
import jax.numpy as jnp

from jaxborg.actions.pids import append_pid_to_row_allow_duplicates
from jaxborg.constants import (
    ACTIVITY_NONE,
    ACTIVITY_SCAN,
    MAX_TRACKED_SUSPICIOUS_PIDS,
    NUM_BLUE_AGENTS,
)
from jaxborg.state import SimulatorConst, SimulatorState


def apply_blue_monitor(state: SimulatorState, const: SimulatorConst, agent_id: int | None = None) -> SimulatorState:
    if agent_id is None:
        for b in range(NUM_BLUE_AGENTS):
            state = apply_blue_monitor(state, const, b)
        return state

    covers = const.blue_agent_hosts[agent_id]
    if state.blue_decoy_sources is not None:
        state = state.replace(
            blue_old_decoy_sources=jnp.where(covers[:, None], state.blue_decoy_sources, state.blue_old_decoy_sources),
            blue_decoy_sources=jnp.where(covers[:, None], -1, state.blue_decoy_sources),
        )
    has_any_activity = state.red_activity_this_step != ACTIVITY_NONE
    has_scan_activity = state.red_activity_this_step == ACTIVITY_SCAN
    newly_detected = has_any_activity & covers
    # Check for any process creation event including no-PID sentinels (-2).
    # CybORG's events.process_creation includes green FP events (no PID).
    has_process_creation_events = jnp.any(state.host_process_creation_pids != -1, axis=1)
    # CybORG: scans create network_connection events, exploits create process_creation events
    host_activity_detected = state.host_activity_detected | (has_scan_activity & covers)
    # CybORG stores process_creation events on the host object regardless of blue
    # coverage. Monitor only ages/clears events on covered hosts. On uncovered hosts
    # the events (and the derived detection flag) persist indefinitely.
    host_exploit_detected = state.host_exploit_detected | has_process_creation_events
    # CybORG Monitor ages events: old = current, then clear current for covered hosts.
    # Observations read old | current, giving events 2-cycle persistence.
    old_host_activity_detected = jnp.where(covers, host_activity_detected, state.old_host_activity_detected)
    aged_host_activity_detected = jnp.where(covers, False, host_activity_detected)
    old_host_exploit_detected = jnp.where(covers, host_exploit_detected, state.old_host_exploit_detected)
    aged_host_exploit_detected = jnp.where(covers, False, host_exploit_detected)
    host_suspicious_process = state.host_suspicious_process | newly_detected

    # Only nonnegative PIDs can be appended. Stop after the last such slot
    # on a covered host, preserving holes, duplicates and insertion order.
    # No-PID events (-2) still count for detection and clearing.
    events = state.host_process_creation_pids
    # Keep the original fixed scan for custom states with a different queue width.
    slot_limit = MAX_TRACKED_SUSPICIOUS_PIDS
    if events.shape[1] == MAX_TRACKED_SUSPICIOUS_PIDS:
        slots = jnp.arange(MAX_TRACKED_SUSPICIOUS_PIDS, dtype=jnp.int32)
        slot_limit = jnp.max(jnp.where(covers[:, None] & (events >= 0), slots + 1, 0))

    def _ingest_one_host(suspicious_row, event_row, covered):
        def _append_slot(slot, pid_row):
            return append_pid_to_row_allow_duplicates(pid_row, event_row[slot])

        updated_row = jax.lax.fori_loop(0, slot_limit, _append_slot, suspicious_row)
        return jnp.where(covered, updated_row, suspicious_row)

    updated_agent_rows = jax.vmap(_ingest_one_host)(
        state.blue_suspicious_pids[agent_id],
        events,
        covers,
    )
    blue_suspicious_pids = state.blue_suspicious_pids.at[agent_id].set(updated_agent_rows)

    cleared_events = jnp.where(covers[:, None], -1, events)
    return state.replace(
        host_activity_detected=aged_host_activity_detected,
        old_host_activity_detected=old_host_activity_detected,
        host_exploit_detected=aged_host_exploit_detected,
        old_host_exploit_detected=old_host_exploit_detected,
        host_suspicious_process=host_suspicious_process,
        blue_suspicious_pids=blue_suspicious_pids,
        host_process_creation_pids=cleared_events,
    )
