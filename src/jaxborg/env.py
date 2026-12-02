from functools import partial
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
from flax import struct
from jaxmarl.environments.multi_agent_env import MultiAgentEnv, State
from jaxmarl.environments.spaces import Box, Discrete

from jaxborg.actions.blue_monitor import apply_blue_monitor
from jaxborg.actions.duration import (
    RedAgentOverrides,
    process_blue_with_duration,
    process_red_with_duration,
)
from jaxborg.actions.encoding import (
    BLUE_ALLOW_TRAFFIC_END,
    BLUE_BLOCK_TRAFFIC_START,
    RED_WITHDRAW_END,
)
from jaxborg.actions.masking import compute_blue_action_mask
from jaxborg.actions.pids import append_pid_to_row
from jaxborg.actions.red_common import apply_red_session_check, observed_exploit_ports
from jaxborg.blue_observation_contract import blue_obs_size
from jaxborg.constants import CC4_CONFIG, COMPROMISE_USER
from jaxborg.observations import get_blue_obs, get_red_obs, update_blue_observation_memory
from jaxborg.reassignment import reassign_cross_subnet_sessions
from jaxborg.reward_config import RewardConfig
from jaxborg.rewards import advance_mission_phase, compute_reward_breakdown
from jaxborg.scenarios.cc4.red_fsm import fsm_red_init_states
from jaxborg.scenarios.cc4.topology import (
    build_topology,
    load_topology,
)
from jaxborg.scenarios.cc4.topology_roles import assign_resilience_roles_from_const, count_resilience_candidates
from jaxborg.scenarios.config import ScenarioConfig
from jaxborg.state import SimulatorConst, SimulatorState, create_initial_state
from jaxborg.training_topology_sampling import sample_training_topology_indices


def apply_all_actions(
    state: SimulatorState,
    const: SimulatorConst,
    blue_actions: jnp.ndarray,
    red_actions: jnp.ndarray,
    key_green: chex.PRNGKey,
    red_keys: jnp.ndarray,
    red_overrides: RedAgentOverrides | None = None,
    blue_keys: jnp.ndarray = None,
    red_creation_visible_sessions_override: jnp.ndarray | None = None,
    red_primary_session_only: jax.Array | None = None,
) -> SimulatorState:
    """Apply one CybORG step in CybORG's deterministic priority order.

    Split into 3 typed phases matching CybORG's execution order:
    traffic-control blue → other blue → green → red. Each loop body handles
    only its own action type, eliminating the 3-level nested jax.lax.cond
    that would force XLA to evaluate all 3 branches per iteration.

    Order correctness: CybORG sorts by priority (ControlTraffic=1, else=99)
    via a stable sort, then executes in agent-interface dict-insertion order
    within each tier (blue 0..4 → green hosts → red 0..5). The bandwidth
    shuffle in CybORG's sort_action_order is a no-op for CC4 (every action
    has bandwidth_usage=0 → no drops, returned list is the un-shuffled
    priority sort). The JAX derivation reproduces this exactly; verified
    against real CybORG traces by the differential test suite.
    """
    n_blue = blue_actions.shape[0]
    n_red = red_actions.shape[0]
    state = state.replace(blue_recovered_this_step=jnp.zeros_like(state.blue_recovered_this_step))

    if red_overrides is None:
        red_overrides = RedAgentOverrides.identity(n_red)

    # CybORG sorts actions by priority (ControlTraffic=1, else=99) then
    # executes in deterministic agent-interface insertion order within each
    # tier.  The shuffle in sort_action_order() is only for bandwidth
    # checking (all bandwidth_usage=0 in CC4, so effectively a no-op).
    # Match this by using a fixed order within each phase.

    # --- Phase 1: Blue agents (traffic-control first, then others) ---
    is_traffic = (blue_actions >= BLUE_BLOCK_TRAFFIC_START) & (blue_actions < BLUE_ALLOW_TRAFFIC_END)
    blue_order = jnp.arange(n_blue, dtype=jnp.int32)
    blue_priority = jnp.where(is_traffic, 0, 1)
    # Deterministic sort by priority; stable sort preserves agent index order
    # within the same tier, matching CybORG's dict insertion order.
    blue_order = blue_order[jnp.argsort(blue_priority, stable=True)]

    if blue_keys is None:
        blue_keys = jax.random.split(jax.random.PRNGKey(0), n_blue)

    # n_blue is small (5) and static; unroll for stronger XLA fusion / no while carrier.
    for i in range(n_blue):
        b = blue_order[i]
        state = process_blue_with_duration(state, const, b, blue_actions[b], blue_keys[b])

    # --- Phase 2: Green agents (vmap+scatter) ---
    # CybORG's FSM calls get_action() for ALL agents BEFORE any execute().
    # server_session (used for exploit 1/N roll) therefore reflects the
    # previous step's observation — it does NOT include phishing sessions
    # created in the current step.  Snapshot the pre-green count and pass
    # it to the red phase so exploit creation-time N matches CybORG's
    # get_action() timing.
    pre_green_visible_sessions = state.red_server_session_count

    from jaxborg.actions.green_vmap import apply_green_agents_vmapped

    state = apply_green_agents_vmapped(state, const, key_green)

    # --- Phase 3: Red agents (deterministic order matching CybORG) ---
    # red_order = arange so r == i; n_red is small (6) and static — unroll directly.
    for r in range(n_red):
        creation_visible_sessions = (
            pre_green_visible_sessions[r]
            if red_creation_visible_sessions_override is None
            else red_creation_visible_sessions_override[r]
        )
        if red_primary_session_only is not None:
            # Mixed learned/FSM batches select the rule per environment at
            # the same pre-green snapshot used by the standalone FSM path.
            creation_visible_sessions = jnp.where(red_primary_session_only, 1, creation_visible_sessions)
        state = process_red_with_duration(
            state,
            const,
            r,
            red_actions[r],
            red_keys[r],
            forced_primary_host=red_overrides.primary_hosts[r],
            forced_primary_pid=red_overrides.primary_pids[r],
            run_session_check=False,
            creation_visible_sessions_override=creation_visible_sessions,
        )

    # --- Post-step processing ---

    # CybORG's server_session dict accumulates session IDs monotonically —
    # entries are never removed even after Blue Restore or cross-subnet
    # reassignment.  CybORG processes the exploit action's observation
    # red_server_session_count is now maintained as a cumulative counter:
    # incremented in green_vmap (phishing) and reassignment (session transfer).
    # No HWM update needed here.

    state = reassign_cross_subnet_sessions(state, const)

    for b in range(n_blue):
        state = apply_blue_monitor(state, const, b)

    for r in range(n_red):
        session_check_key = jax.random.fold_in(jnp.asarray(red_keys[r], dtype=jnp.uint32), jnp.int32(931))
        state = apply_red_session_check(
            state,
            const,
            r,
            session_check_key,
            forced_primary_host=red_overrides.session_check_hosts[r],
            forced_primary_pid=red_overrides.session_check_pids[r],
        )

    # CybORG's _process_new_observations adds ALL hosts from the observation
    # to host_states.  The observation includes every host where the agent has
    # a session.  Mark these so JAX's FSM knowledge matches CybORG's.
    fsm_host_entered = state.fsm_host_entered | state.red_sessions

    # Re-gate ``red_impact_attempted`` against post-reassignment / post-session-check
    # sessions.  CybORG's BlueRewardMachine evaluates ``len(active sessions) > 0``
    # for each agent that submitted an Impact action AT REWARD TIME, after
    # ``different_subnet_agent_reassignment`` and the per-agent RedSessionCheck
    # end-turn actions have run (SimulationController._step:278-309 → :306).
    # An agent that did Impact during the red phase but lost all of its sessions
    # to cross-subnet reassignment before reward computation is therefore *not*
    # charged the RIA penalty; the per-host array consumed by reward calculation
    # must reflect this gate.
    agent_has_session = jnp.any(state.red_sessions & const.host_active[None, :], axis=1)
    red_impact_attempted = jnp.any(
        state.red_impact_attempted_by_agent & agent_has_session[:, None],
        axis=0,
    )

    state = update_blue_observation_memory(state, const)
    return state.replace(
        fsm_host_entered=fsm_host_entered,
        red_impact_attempted=red_impact_attempted,
    )


@struct.dataclass
class ScenarioEnvState:
    state: SimulatorState
    const: SimulatorConst


def _init_red_state(const: SimulatorConst, state: SimulatorState) -> SimulatorState:
    red_sessions = state.red_sessions
    red_session_count = state.red_session_count
    red_privilege = state.red_privilege
    red_discovered = state.red_discovered_hosts | const.red_initial_discovered_hosts
    red_scanned = state.red_scanned_hosts | const.red_initial_scanned_hosts
    fsm_states = state.fsm_host_states
    host_compromised = state.host_compromised
    red_scan_anchor_host = state.red_scan_anchor_host
    red_session_is_abstract = state.red_session_is_abstract
    red_primary_pid = state.red_primary_pid
    red_abstract_host_rank = state.red_abstract_host_rank
    red_next_abstract_rank = state.red_next_abstract_rank
    red_scanned_source_hosts = state.red_scanned_source_hosts
    red_scanned_ports = state.red_scanned_ports
    red_scan_source_pid = state.red_scan_source_pid
    red_session_pids = state.red_session_pids
    red_session_abstract_pids = state.red_session_abstract_pids
    red_next_pid = state.red_next_pid
    fsm_host_entered = state.fsm_host_entered

    # Only red_agent_0 is active at reset; others activate via session reassignment
    red_agent_active = state.red_agent_active.at[0].set(True)
    initial_observed_ports = jax.vmap(lambda h: observed_exploit_ports(state, h))(
        jnp.arange(state.host_services.shape[0], dtype=jnp.int32)
    )

    n_red = state.red_agent_active.shape[0]
    for r in range(n_red):
        start_host = const.red_start_hosts[r]
        is_active = red_agent_active[r]
        # Push is_active into scalar/row/column-scoped scatters: when False, the
        # scatter writes the prior value back (no-op).  Avoids materializing full
        # (NUM_RED, GLOBAL_MAX_HOSTS, ...) arrays under both branches of jnp.where
        # for each of the ~15 fields below.  Behavior is identical.
        red_sessions = red_sessions.at[r, start_host].set(jnp.where(is_active, True, red_sessions[r, start_host]))
        red_session_count = red_session_count.at[r, start_host].set(
            jnp.where(is_active, jnp.int32(1), red_session_count[r, start_host])
        )
        red_session_is_abstract = red_session_is_abstract.at[r, start_host].set(
            jnp.where(is_active, True, red_session_is_abstract[r, start_host])
        )
        red_abstract_host_rank = red_abstract_host_rank.at[r, start_host].set(
            jnp.where(is_active, jnp.int32(0), red_abstract_host_rank[r, start_host])
        )
        red_next_abstract_rank = red_next_abstract_rank.at[r].set(
            jnp.where(is_active, jnp.int32(1), red_next_abstract_rank[r])
        )
        pid_row = red_session_pids[r, start_host]
        red_session_pids = red_session_pids.at[r, start_host].set(
            jnp.where(is_active, append_pid_to_row(pid_row, red_next_pid), pid_row)
        )
        abstract_pid_row = red_session_abstract_pids[r, start_host]
        red_session_abstract_pids = red_session_abstract_pids.at[r, start_host].set(
            jnp.where(is_active, append_pid_to_row(abstract_pid_row, red_next_pid), abstract_pid_row)
        )
        red_primary_pid = red_primary_pid.at[r].set(jnp.where(is_active, red_next_pid, red_primary_pid[r]))
        red_next_pid = jnp.where(is_active, red_next_pid + 1, red_next_pid)
        red_privilege = red_privilege.at[r, start_host].set(
            jnp.where(is_active, jnp.int32(COMPROMISE_USER), red_privilege[r, start_host])
        )
        # CybORG pre-seeds aspace.ip_address with the start host at reset
        # for ALL agents (including initially inactive ones).  Always mark
        # start host as discovered so ScenarioEnv action replay has the correct
        # action space.  FsmRedCC4Env._strip_inactive_red_reset_knowledge
        # will clear this for inactive agents to match the FSM's host_states.
        red_discovered = red_discovered.at[r, start_host].set(True)
        host_compromised = host_compromised.at[start_host].set(
            jnp.where(
                is_active,
                jnp.maximum(host_compromised[start_host], COMPROMISE_USER),
                host_compromised[start_host],
            )
        )
        fsm_states = fsm_states.at[r].set(jnp.where(is_active, fsm_red_init_states(const, r), fsm_states[r]))
        fsm_host_entered = fsm_host_entered.at[r, start_host].set(
            jnp.where(is_active, True, fsm_host_entered[r, start_host])
        )
        red_scan_anchor_host = red_scan_anchor_host.at[r].set(jnp.where(is_active, start_host, red_scan_anchor_host[r]))
        initially_scanned = const.red_initial_scanned_hosts[r]
        prior_scan_col = red_scanned_source_hosts[r, :, start_host]
        red_scanned_source_hosts = red_scanned_source_hosts.at[r, :, start_host].set(
            jnp.where(is_active, initially_scanned, prior_scan_col)
        )
        prior_scanned_ports = red_scanned_ports[r]
        initial_scanned_ports = jnp.where(
            initially_scanned[:, None],
            initial_observed_ports,
            prior_scanned_ports,
        )
        red_scanned_ports = red_scanned_ports.at[r].set(
            jnp.where(is_active, initial_scanned_ports, prior_scanned_ports)
        )
        # Record scan-owning PID for initial knowledge sourced from start_host.
        has_initial_scan = jnp.any(initially_scanned)
        red_scan_source_pid = red_scan_source_pid.at[r, start_host].set(
            jnp.where(
                is_active & has_initial_scan,
                red_primary_pid[r],
                red_scan_source_pid[r, start_host],
            )
        )

    # CybORG's server_session dict gets one entry per active agent at reset
    # (the initial RedAbstractSession).  Set the cumulative counter to 1 for
    # initially active agents, 0 for inactive.
    red_server_session_count = red_agent_active.astype(jnp.int32)

    return state.replace(
        red_sessions=red_sessions,
        red_session_count=red_session_count,
        red_abstract_session_count=red_session_count,  # at reset, all sessions are abstract (primary)
        red_server_session_count=red_server_session_count,
        red_privilege=red_privilege,
        red_discovered_hosts=red_discovered,
        red_scanned_hosts=red_scanned,
        red_scanned_source_hosts=red_scanned_source_hosts,
        red_scanned_ports=red_scanned_ports,
        red_scan_source_pid=red_scan_source_pid,
        red_scan_anchor_host=red_scan_anchor_host,
        red_primary_pid=red_primary_pid,
        host_compromised=host_compromised,
        fsm_host_states=fsm_states,
        fsm_host_entered=fsm_host_entered,
        red_session_is_abstract=red_session_is_abstract,
        red_abstract_host_rank=red_abstract_host_rank,
        red_next_abstract_rank=red_next_abstract_rank,
        red_session_pids=red_session_pids,
        red_session_abstract_pids=red_session_abstract_pids,
        red_next_pid=red_next_pid,
        red_agent_active=red_agent_active,
    )


def _normalize_topology_paths(topology_path: str | Path | Sequence[str | Path]) -> tuple[Path, ...]:
    if isinstance(topology_path, (str, Path)):
        paths = (Path(topology_path),)
    else:
        paths = tuple(Path(path) for path in topology_path)
    if not paths:
        raise ValueError("topology_path must contain at least one snapshot path")
    return paths


class ScenarioEnv(MultiAgentEnv):
    def __init__(
        self,
        num_steps: Optional[int] = None,
        *,
        topology_mode: str = "generative",
        training_mode: bool = False,
        topology_path: str | Path | Sequence[str | Path] | None = None,
        scenario_config: ScenarioConfig = CC4_CONFIG,
        op_zone_min_servers: int | None = None,
        mission_bank: Sequence[Sequence[float]] | None = None,
        mission_bank_amplify: float = 1.0,
        phase_boundary_bank: Sequence[Sequence[int]] | None = None,
        phase_rewards_bank: Sequence | None = None,
        reward_config: RewardConfig = RewardConfig(),
        cia_host_penalty_cap: float | None = None,
        red_reward: str = "zero_sum",
        blue_block_policy: str = "cc4",
        cage4_enhanced_obs: bool = False,
        blue_observation_version: int = 2,
    ):
        if red_reward not in ("zero_sum", "damage"):
            raise ValueError(f"unknown red_reward {red_reward!r}")
        if blue_block_policy not in ("cc4", "mission_safe"):
            raise ValueError(f"unknown blue_block_policy {blue_block_policy!r}")
        # Both default to the stock CC4 contract; see GameVariant for what the
        # alternatives change and why they are opt-in.
        self.reward_config = reward_config
        self.cia_host_penalty_cap = cia_host_penalty_cap
        self.red_reward = red_reward
        self.blue_block_policy = blue_block_policy
        self.cage4_enhanced_obs = cage4_enhanced_obs
        self.blue_observation_version = blue_observation_version
        self.cfg = scenario_config
        self.num_steps = num_steps if num_steps is not None else scenario_config.max_steps
        self.training_mode = training_mode
        self.op_zone_min_servers = op_zone_min_servers
        self._const_bank = None
        self._const_bank_size = 0

        # Phase 6 axis B — per-reset CIA-component multiplier bank.  When
        # ``mission_bank`` is None or empty, we behave exactly as before
        # (no per-reset variation, multipliers are implicitly (1, 1, 1)).
        # Otherwise stack the bank as a (N, 3) float32 array on self and
        # sample an index in ``_select_const``.  ``mission_bank_amplify``
        # scales the *entire* sampled triple element-wise — so amplify=10
        # with bank entry (1, 3, 1) yields (10, 30, 10), not (1, 30, 1).
        if mission_bank is None or len(mission_bank) == 0:
            self._mission_bank = None
            self._mission_bank_size = 0
        else:
            arr = jnp.asarray(mission_bank, dtype=jnp.float32)
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(f"mission_bank must be a sequence of 3-tuples (LWF, ASF, RIA); got shape {arr.shape}")
            amplify = float(mission_bank_amplify)
            self._mission_bank = arr * amplify
            self._mission_bank_size = int(arr.shape[0])

        # Phase 6 P2 — phase-boundary jitter bank. Per-reset sample of
        # (phase0_start, phase1_start, phase2_start). Replaces
        # ``const.phase_boundaries`` so phase transitions, allow-list flips,
        # and phase_rewards index switches all move with the sampled split.
        # Empty/None → fast path, behavior unchanged.
        if phase_boundary_bank is None or len(phase_boundary_bank) == 0:
            self._phase_boundary_bank = None
            self._phase_boundary_bank_size = 0
        else:
            pb_arr = jnp.asarray(phase_boundary_bank, dtype=jnp.int32)
            if pb_arr.ndim != 2 or pb_arr.shape[1] != 3:
                raise ValueError(f"phase_boundary_bank must be a sequence of 3-tuples; got shape {pb_arr.shape}")
            self._phase_boundary_bank = pb_arr
            self._phase_boundary_bank_size = int(pb_arr.shape[0])

        # Phase 6 P3 — phase_rewards bank (crown-jewel rotation). Per-reset
        # sample of an entire (MISSION_PHASES, NUM_SUBNETS, 3) phase_rewards
        # array. Each entry rotates which subnet is "high-value" in which
        # phase, so the same physical topology generates different reward
        # gradients per episode and the policy must read state instead of
        # memorizing subnet indices. Empty/None → fast path, unchanged.
        if phase_rewards_bank is None or len(phase_rewards_bank) == 0:
            self._phase_rewards_bank = None
            self._phase_rewards_bank_size = 0
        else:
            pr_arr = jnp.asarray(phase_rewards_bank, dtype=jnp.float32)
            if pr_arr.ndim != 4:
                raise ValueError(
                    "phase_rewards_bank entries must be (MISSION_PHASES, NUM_SUBNETS, 3) "
                    f"arrays; got shape {pr_arr.shape}"
                )
            self._phase_rewards_bank = pr_arr
            self._phase_rewards_bank_size = int(pr_arr.shape[0])
        if topology_path is not None:
            if topology_mode != "generative":
                raise ValueError(
                    f"topology_path is mutually exclusive with topology_mode={topology_mode!r}; "
                    "leave topology_mode unset (or set to 'generative') when supplying a snapshot"
                )
            topology_paths = _normalize_topology_paths(topology_path)
            consts = [
                load_topology(path, training_mode=training_mode, scenario_config=scenario_config)
                for path in topology_paths
            ]
            if reward_config.name == "shaping" and any(count_resilience_candidates(c) < 3 for c in consts):
                raise ValueError("shaping requires at least three active operational-zone servers")
            self._const_bank = jax.tree.map(
                lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]),
                *consts,
            )
            self._const_bank_size = len(consts)
            self.topology_mode = "snapshot"
        elif topology_mode != "generative":
            raise ValueError(f"Unknown topology_mode={topology_mode!r}")
        else:
            if reward_config.name == "shaping" and (op_zone_min_servers is None or 2 * op_zone_min_servers < 3):
                raise ValueError("shaping requires a generative floor of at least three operational-zone servers")
            self.topology_mode = "generative"

        self.blue_agents = [f"blue_{i}" for i in range(self.cfg.num_blue_agents)]
        self.red_agents = [f"red_{i}" for i in range(self.cfg.num_red_agents)]

        super().__init__(num_agents=self.cfg.num_blue_agents + self.cfg.num_red_agents)
        # JaxMARL initialises ``agents`` to generic ``agent_N`` names. Keep
        # the simulator's public action/observation keys aligned with the
        # domain-specific names used throughout JAXborg.
        self.agents = self.blue_agents + self.red_agents

        for agent in self.blue_agents:
            self.action_spaces[agent] = Discrete(BLUE_ALLOW_TRAFFIC_END)
            self.observation_spaces[agent] = Box(
                low=0.0,
                high=2.0 if cage4_enhanced_obs else 1.0,
                shape=(blue_obs_size(cage4_enhanced_obs, blue_observation_version),),
                dtype=jnp.float32,
            )
        for agent in self.red_agents:
            self.action_spaces[agent] = Discrete(RED_WITHDRAW_END)
            self.observation_spaces[agent] = Box(low=0.0, high=1.0, shape=(self.cfg.blue_obs_size,), dtype=jnp.float32)

    def _select_const(
        self,
        key: chex.PRNGKey,
        topology_index: int | jax.Array | None = None,
    ) -> SimulatorConst:
        # Split the input key so each bank's index sample is independent of
        # (and reproducible from) the same input key — same input key →
        # same const + same triples + same boundaries + same crown-jewel.
        key_const, key_mission, key_pb, key_pr = jax.random.split(key, 4)

        if self._const_bank is None:
            if topology_index is not None:
                raise ValueError("topology_index requires a configured topology snapshot bank")
            const = build_topology(
                key_const,
                num_steps=self.num_steps,
                training_mode=self.training_mode,
                op_zone_min_servers=self.op_zone_min_servers,
            )
        else:
            if topology_index is None:
                bank_idx = jax.random.randint(key_const, (), 0, self._const_bank_size)
            else:
                bank_idx = jnp.asarray(topology_index)
                if bank_idx.ndim != 0 or not jnp.issubdtype(bank_idx.dtype, jnp.integer):
                    raise TypeError("topology_index must be a scalar integer")
                # Traced indices come from validated internal enumerations and
                # cannot be converted to Python here. Concrete Python/JAX
                # scalar callers receive an immediate range error.
                if not isinstance(bank_idx, jax.core.Tracer):
                    concrete_index = int(bank_idx)
                    if not 0 <= concrete_index < self._const_bank_size:
                        raise IndexError(
                            f"topology_index must be in [0, {self._const_bank_size}), got {concrete_index}"
                        )
                bank_idx = bank_idx.astype(jnp.int32)
            const = jax.tree.map(lambda x: x[bank_idx], self._const_bank)
            # Snapshots save the ``max_steps`` they were generated against
            # (e.g. 500), but the env's caller may want a different episode
            # length via ``num_steps``.  Override here so ``done = state.time
            # >= max_steps`` honours the env's configuration rather than the
            # snapshot's default.
            const = const.replace(max_steps=jnp.int32(self.num_steps))

        # Phase 6 P3 — crown-jewel rotation. Replace ``const.phase_rewards``
        # with a sampled bank entry BEFORE the mission-bank multiplier so
        # both transformations compose: bank picks "which subnet is the
        # crown jewel this episode," then multiplier scales the per-component
        # weights. Skipped on fast path when no bank is configured.
        if self._phase_rewards_bank is not None:
            pr_idx = jax.random.randint(key_pr, (), 0, self._phase_rewards_bank_size)
            const = const.replace(phase_rewards=self._phase_rewards_bank[pr_idx])

        # Phase 6 axis B — post-multiply ``const.phase_rewards`` by a sampled
        # ``(LWF, ASF, RIA)`` triple.  Mirrors the diversity-branch approach
        # (topology.py:540–555): keeps SimulatorState shape unchanged and
        # leaves rewards.py untouched.  Skipped on the fast path when no
        # bank was configured.
        if self._mission_bank is not None:
            mp_idx = jax.random.randint(key_mission, (), 0, self._mission_bank_size)
            mp_multipliers = self._mission_bank[mp_idx]  # (3,) float32
            phase_rewards = const.phase_rewards * mp_multipliers[None, None, :]
            const = const.replace(phase_rewards=phase_rewards)

        # Phase 6 P2 — phase-boundary jitter. Replace ``const.phase_boundaries``
        # with a sampled bank entry. Phase transitions, allow-list flips,
        # and per-phase reward emphasis all reindex against the sampled split.
        if self._phase_boundary_bank is not None:
            pb_idx = jax.random.randint(key_pb, (), 0, self._phase_boundary_bank_size)
            const = const.replace(phase_boundaries=self._phase_boundary_bank[pb_idx])

        return const

    def reset(self, key: chex.PRNGKey) -> Tuple[Dict[str, chex.Array], ScenarioEnvState]:
        const = self._select_const(key).replace(
            cage4_enhanced_obs=self.cage4_enhanced_obs, blue_observation_version=self.blue_observation_version
        )
        return self._reset_from_const(const, key)

    @property
    def topology_bank_size(self) -> int:
        return self._const_bank_size

    @partial(jax.jit, static_argnums=[0])
    def reset_batch(self, keys: chex.Array, topology_key: chex.PRNGKey):
        """Reset a parallel training batch with unique topology-bank entries."""
        if self._const_bank is None:
            return jax.vmap(self.reset)(keys)
        indices = sample_training_topology_indices(topology_key, self._const_bank_size, keys.shape[0])
        return jax.vmap(self.reset_at_topology)(keys, indices)

    def reset_at_topology(
        self,
        key: chex.PRNGKey,
        topology_index: int | jax.Array,
    ) -> Tuple[Dict[str, chex.Array], ScenarioEnvState]:
        """Reset on one exact snapshot-bank entry while retaining dynamic RNG."""
        const = self._select_const(key, topology_index=topology_index).replace(
            cage4_enhanced_obs=self.cage4_enhanced_obs, blue_observation_version=self.blue_observation_version
        )
        return self._reset_from_const(const, key)

    def _assign_reward_roles(self, state, const, key):
        # Role assignment consumes a derived key without changing simulator RNG.
        role_key = jax.random.fold_in(jax.random.PRNGKey(0) if key is None else key, 0xC1A)
        roles = assign_resilience_roles_from_const(const, role_key)
        # The role helper's unchecked tail can contain non-candidates when a
        # stock topology has fewer than three servers. Reject that whole map.
        from jaxborg.constants import SUBNET_IDS

        eligible = (
            const.host_active
            & const.host_is_server
            & (
                (const.host_subnet == SUBNET_IDS["OPERATIONAL_ZONE_A"])
                | (const.host_subnet == SUBNET_IDS["OPERATIONAL_ZONE_B"])
            )
        )
        return state.replace(host_resilience_role=jnp.where(jnp.sum(eligible) >= 3, roles, 0))

    def _reset_from_const(self, const: SimulatorConst, key=None) -> Tuple[Dict[str, chex.Array], ScenarioEnvState]:
        state = create_initial_state(self.cfg)
        state = state.replace(
            host_services=jnp.array(const.initial_services),
            host_max_pid=const.host_initial_max_pid,
        )
        state = self._assign_reward_roles(state, const, key)
        state = _init_red_state(const, state)
        if const.cage4_enhanced_obs and const.blue_observation_version >= 2:
            from jaxborg.blue_ioc import initialize_blue_ioc

            state = initialize_blue_ioc(state)

        env_state = ScenarioEnvState(state=state, const=const)
        obs = self.get_obs(env_state)
        return obs, env_state

    @partial(jax.jit, static_argnums=[0])
    def _reset_state(self, env_state: ScenarioEnvState, key: chex.PRNGKey) -> ScenarioEnvState:
        """Reset with a new random topology (for auto-reset)."""
        const = self._select_const(key).replace(
            cage4_enhanced_obs=self.cage4_enhanced_obs, blue_observation_version=self.blue_observation_version
        )
        return self._reset_state_from_const(const, key)

    @partial(jax.jit, static_argnums=[0])
    def _reset_state_at_topology(
        self,
        env_state: ScenarioEnvState,
        key: chex.PRNGKey,
        topology_index: int | jax.Array,
    ) -> ScenarioEnvState:
        """Auto-reset state on one exact topology while retaining dynamic RNG."""
        const = self._select_const(key, topology_index=topology_index).replace(
            cage4_enhanced_obs=self.cage4_enhanced_obs, blue_observation_version=self.blue_observation_version
        )
        return self._reset_state_from_const(const, key)

    def _reset_state_from_const(self, const: SimulatorConst, key=None) -> ScenarioEnvState:
        state = create_initial_state(self.cfg)
        state = state.replace(
            host_services=const.initial_services,
            host_max_pid=const.host_initial_max_pid,
        )
        state = self._assign_reward_roles(state, const, key)
        state = _init_red_state(const, state)
        if const.cage4_enhanced_obs and const.blue_observation_version >= 2:
            from jaxborg.blue_ioc import initialize_blue_ioc

            state = initialize_blue_ioc(state)
        return ScenarioEnvState(state=state, const=const)

    @partial(jax.jit, static_argnums=[0])
    def _reset_state_batch(
        self,
        env_states: ScenarioEnvState,
        keys: chex.Array,
        topology_key: chex.PRNGKey,
    ) -> ScenarioEnvState:
        """Auto-reset a training batch, sampling bank entries without replacement."""
        if self._const_bank is None:
            return jax.vmap(self._reset_state)(env_states, keys)
        indices = sample_training_topology_indices(topology_key, self._const_bank_size, keys.shape[0])
        return jax.vmap(self._reset_state_at_topology)(env_states, keys, indices)

    @partial(jax.jit, static_argnums=[0])
    def step(
        self,
        key: chex.PRNGKey,
        state: ScenarioEnvState,
        actions: Dict[str, chex.Array],
        reset_state: Optional[State] = None,
    ) -> Tuple[Dict[str, chex.Array], ScenarioEnvState, Dict[str, float], Dict[str, bool], Dict]:
        key, key_reset = jax.random.split(key)
        obs_st, states_st, rewards, dones, infos = self.step_env(key, state, actions)

        if reset_state is not None:
            states_re = reset_state
        else:
            states_re = self._reset_state(states_st, key_reset)
        obs_re = self.get_obs(states_re)

        states = jax.tree.map(
            lambda x, y: jax.lax.select(dones["__all__"], x, y),
            states_re,
            states_st,
        )
        obs = jax.tree.map(
            lambda x, y: jax.lax.select(dones["__all__"], x, y),
            obs_re,
            obs_st,
        )
        return obs, states, rewards, dones, infos

    @partial(jax.jit, static_argnums=[0])
    def step_env(
        self,
        key: chex.PRNGKey,
        env_state: ScenarioEnvState,
        actions: Dict[str, chex.Array],
        red_creation_visible_sessions_override: jnp.ndarray | None = None,
        red_primary_session_only: jax.Array | None = None,
    ) -> Tuple[Dict[str, chex.Array], ScenarioEnvState, Dict[str, float], Dict[str, bool], Dict]:
        state = env_state.state
        const = env_state.const
        n_blue = self.cfg.num_blue_agents
        n_red = self.cfg.num_red_agents
        n_hosts = self.cfg.num_hosts

        key, key_green, key_red, key_blue = jax.random.split(key, 4)
        red_keys = jax.random.split(key_red, n_red)
        blue_keys = jax.random.split(key_blue, n_blue)

        state = advance_mission_phase(state, const)

        state = state.replace(
            red_scan_success=jnp.zeros(n_red, dtype=jnp.bool_),
            red_exploit_success=jnp.zeros(n_red, dtype=jnp.bool_),
            red_discover_success=jnp.zeros(n_red, dtype=jnp.bool_),
            red_activity_this_step=jnp.zeros(n_hosts, dtype=jnp.int32),
            green_lwf_this_step=jnp.zeros(n_hosts, dtype=jnp.bool_),
            green_asf_this_step=jnp.zeros(n_hosts, dtype=jnp.bool_),
            red_impact_attempted=jnp.zeros(n_hosts, dtype=jnp.bool_),
            red_impact_attempted_by_agent=jnp.zeros((n_red, n_hosts), dtype=jnp.bool_),
        )

        blue_action_arr = jnp.array([actions[f"blue_{b}"] for b in range(n_blue)], dtype=jnp.int32)
        red_action_arr = jnp.array([actions[f"red_{r}"] for r in range(n_red)], dtype=jnp.int32)

        state = apply_all_actions(
            state,
            const,
            blue_action_arr,
            red_action_arr,
            key_green,
            red_keys,
            red_overrides=RedAgentOverrides.identity(n_red),
            blue_keys=blue_keys,
            red_creation_visible_sessions_override=red_creation_visible_sessions_override,
            red_primary_session_only=red_primary_session_only,
        )

        reward_breakdown = compute_reward_breakdown(
            state,
            const,
            state.red_impact_attempted,
            state.green_lwf_this_step,
            state.green_asf_this_step,
            blue_actions=blue_action_arr,
            reward_config=self.reward_config,
            cia_host_penalty_cap=self.cia_host_penalty_cap,
        )
        reward = reward_breakdown.total

        state = state.replace(time=state.time + 1)
        done = state.time >= const.max_steps
        state = state.replace(done=jnp.array(done))

        env_state = ScenarioEnvState(state=state, const=const)
        obs = self.get_obs(env_state)

        rewards = {}
        for agent in self.blue_agents:
            rewards[agent] = reward
        # Red negates the selected complete payoff under `zero_sum`, including
        # `asf_reward` (only Blue's BlockTraffic can trigger ASF) and for
        # Blue's Restore `action_cost`. `damage` pays Red only for harm Red
        # can actually cause. See docs/cotraining_collapse.md.
        if self.red_reward == "damage":
            red_reward = -(reward_breakdown.ria_reward + reward_breakdown.lwf_reward)
            if self.reward_config.name == "shaping":
                red_reward = red_reward - reward_breakdown.cia_reward
        else:
            red_reward = -reward
        for agent in self.red_agents:
            rewards[agent] = red_reward

        dones = {agent: done for agent in self.agents}
        dones["__all__"] = done

        info = {
            "reward_default": reward_breakdown.default_reward,
            "reward_shaping": reward_breakdown.shaping_reward,
            "reward_selected": reward,
            "red_reward_selected": red_reward,
            "reward_cia": reward_breakdown.cia_reward,
            "reward_cia_c": reward_breakdown.cia_scores[0],
            "reward_cia_i": reward_breakdown.cia_scores[1],
            "reward_cia_a": reward_breakdown.cia_scores[2],
            "cia_valid": reward_breakdown.cia_valid,
            "reward_ria": reward_breakdown.ria_reward,
            "reward_lwf": reward_breakdown.lwf_reward,
            "reward_asf": reward_breakdown.asf_reward,
            "action_cost": reward_breakdown.action_cost,
            "impact_count": reward_breakdown.ria_count,
            "green_lwf_count": reward_breakdown.lwf_count,
            "green_asf_count": reward_breakdown.asf_count,
        }

        return obs, env_state, rewards, dones, info

    @partial(jax.jit, static_argnums=[0])
    def get_obs(self, env_state: ScenarioEnvState) -> Dict[str, chex.Array]:
        state = env_state.state
        const = env_state.const
        obs = {}
        for b in range(self.cfg.num_blue_agents):
            obs[f"blue_{b}"] = get_blue_obs(state, const, b)
        for r in range(self.cfg.num_red_agents):
            obs[f"red_{r}"] = get_red_obs(state, const, r)
        return obs

    @partial(jax.jit, static_argnums=[0])
    def get_avail_actions(self, env_state: ScenarioEnvState) -> Dict[str, chex.Array]:
        masks = {}
        for i in range(self.cfg.num_blue_agents):
            masks[f"blue_{i}"] = compute_blue_action_mask(
                env_state.const, i, env_state.state, blue_block_policy=self.blue_block_policy
            )
        for agent in self.red_agents:
            masks[agent] = jnp.ones(RED_WITHDRAW_END, dtype=jnp.bool_)
        return masks

    @property
    def name(self) -> str:
        return "CC4"

    @property
    def agent_classes(self) -> dict:
        return {
            "blue_agents": self.blue_agents,
            "red_agents": self.red_agents,
        }
