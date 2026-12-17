import jax
import numpy as np

from jaxborg.actions.blue_monitor import apply_blue_monitor
from jaxborg.actions.pids import PROCESS_EVENT_NO_PID
from jaxborg.constants import MAX_TRACKED_SUSPICIOUS_PIDS
from jaxborg.state import create_initial_const, create_initial_state


def test_batched_monitor_preserves_sparse_pid_order_and_detection():
    target, uncovered, blue_idx = 0, 1, 0
    const = create_initial_const()
    const = const.replace(blue_agent_hosts=const.blue_agent_hosts.at[blue_idx, target].set(True))
    state = create_initial_state()
    # Each batch member has a different last appendable slot. A no-PID
    # event still triggers detection even when the append loop is empty.
    width = MAX_TRACKED_SUSPICIOUS_PIDS
    events = np.full((4, width), -1, dtype=np.int32)
    events[1, 0] = PROCESS_EVENT_NO_PID
    events[2, [0, 2, 4, -1]] = [0, PROCESS_EVENT_NO_PID, 17, 17]
    events[3] = np.arange(width)
    existing = np.full(width, -1, dtype=np.int32)
    existing[[0, 2]] = [12, 13]

    def monitor(event_row):
        before = state.replace(
            blue_suspicious_pids=state.blue_suspicious_pids.at[blue_idx, target].set(existing),
            host_process_creation_pids=state.host_process_creation_pids.at[target]
            .set(event_row)
            .at[uncovered]
            .set(event_row),
        )
        after = apply_blue_monitor(before, const, blue_idx)
        return (
            after.blue_suspicious_pids[blue_idx, target],
            after.old_host_exploit_detected[target],
            after.host_process_creation_pids[target],
            after.host_process_creation_pids[uncovered],
            after.host_exploit_detected[uncovered],
            after.blue_suspicious_pids[blue_idx, uncovered],
        )

    rows, detected, cleared, retained, pending, ignored = jax.jit(jax.vmap(monitor))(events)
    expected = np.tile(existing, (4, 1))
    expected[2, [1, 3, 4]] = [0, 17, 17]
    expected[3, existing < 0] = np.arange(width - 2)
    np.testing.assert_array_equal(rows, expected)
    np.testing.assert_array_equal(detected, [False, True, True, True])
    np.testing.assert_array_equal(cleared, -1)
    np.testing.assert_array_equal(retained, events)
    np.testing.assert_array_equal(pending, detected)
    np.testing.assert_array_equal(ignored, -1)
