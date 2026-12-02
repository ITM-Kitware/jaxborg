import chex
import jax.numpy as jnp
from flax import struct

from jaxborg.actions.encoding import BLUE_RESTORE_END, BLUE_RESTORE_START
from jaxborg.evaluation.cia.jax_resilience import score_resilience_state
from jaxborg.reward_config import RewardConfig
from jaxborg.scenarios.cc4.topology_roles import ROLE_AUTH, ROLE_DB, ROLE_WEB
from jaxborg.state import SimulatorConst, SimulatorState

LWF = 0
ASF = 1
RIA = 2


@struct.dataclass
class RewardBreakdown:
    total: chex.Array
    default_reward: chex.Array
    shaping_reward: chex.Array
    cia_reward: chex.Array
    cia_scores: chex.Array
    cia_valid: chex.Array
    ria_reward: chex.Array
    lwf_reward: chex.Array
    asf_reward: chex.Array
    action_cost: chex.Array
    ria_count: chex.Array
    lwf_count: chex.Array
    asf_count: chex.Array


def compute_reward_breakdown(
    state: SimulatorState,
    const: SimulatorConst,
    impact_hosts: chex.Array,
    green_lwf_hosts: chex.Array,
    green_asf_hosts: chex.Array,
    blue_actions: chex.Array = None,
    *,
    reward_config: RewardConfig = RewardConfig(),
    cia_host_penalty_cap: float | None = None,
) -> RewardBreakdown:
    """Compute blue team shared reward for this step.

    Args:
        state: current SimulatorState (uses mission_phase, host_subnet)
        const: SimulatorConst (uses phase_rewards, host_active)
        impact_hosts: (GLOBAL_MAX_HOSTS,) bool - hosts where red Impact succeeded
        green_lwf_hosts: (GLOBAL_MAX_HOSTS,) bool - source hosts where GreenLocalWork failed
        green_asf_hosts: (GLOBAL_MAX_HOSTS,) bool - source hosts where GreenAccessService failed
        blue_actions: (NUM_BLUE_AGENTS,) int32 - caller-submitted blue actions this step
        cia_host_penalty_cap: optional maximum event penalty magnitude for AUTH/DB/WEB hosts

    Returns:
        RewardBreakdown with total reward and per-term counts.
    """
    phase = state.mission_phase
    subnets = const.host_subnet

    ria_weights = const.phase_rewards[phase, subnets, RIA]
    lwf_weights = const.phase_rewards[phase, subnets, LWF]
    asf_weights = const.phase_rewards[phase, subnets, ASF]

    if cia_host_penalty_cap is not None:
        roles = state.host_resilience_role
        cia_hosts = (roles == ROLE_AUTH) | (roles == ROLE_DB) | (roles == ROLE_WEB)
        # Apply after mission-bank scaling so CIA hosts stay low in every
        # phase. Preserve zero penalties and all untagged hosts' weights.
        ria_weights = jnp.where(cia_hosts, jnp.maximum(ria_weights, -cia_host_penalty_cap), ria_weights)
        lwf_weights = jnp.where(cia_hosts, jnp.maximum(lwf_weights, -cia_host_penalty_cap), lwf_weights)
        asf_weights = jnp.where(cia_hosts, jnp.maximum(asf_weights, -cia_host_penalty_cap), asf_weights)

    active = const.host_active.astype(jnp.float32)

    ria_reward = jnp.sum(impact_hosts.astype(jnp.float32) * ria_weights * active)
    lwf_reward = jnp.sum(green_lwf_hosts.astype(jnp.float32) * lwf_weights * active)
    asf_reward = jnp.sum(green_asf_hosts.astype(jnp.float32) * asf_weights * active)

    # Action cost mirrors CybORG's CC4 contract: -1 per caller-submitted
    # Restore each step (SimulationController._step:310 sums
    # `actions.get(agent, Action()).cost`), regardless of whether the agent
    # is already busy executing a prior Restore. CC4's headline scorer
    # inherits this via `BlueFixedActionWrapper.step`'s `sum(reward.values())`.
    if blue_actions is not None:
        is_restore = (blue_actions >= BLUE_RESTORE_START) & (blue_actions < BLUE_RESTORE_END)
        action_cost = -jnp.sum(is_restore.astype(jnp.float32))
    else:
        action_cost = jnp.float32(0.0)

    default_reward = ria_reward + lwf_reward + asf_reward + action_cost
    roles = state.host_resilience_role
    cia_valid = jnp.all(jnp.any(roles[:, None] == jnp.arange(1, 4)[None, :], axis=0))
    scores = score_resilience_state(state, roles)
    cia_reward = reward_config.scale * jnp.dot(jnp.asarray(reward_config.weights, dtype=jnp.float32), scores)
    # Invalid legacy topologies retain their stock payoff. The counterfactual
    # shaped score is explicitly unavailable instead of claiming zero damage.
    shaping_reward = jnp.where(cia_valid, default_reward + cia_reward, jnp.float32(jnp.nan))
    return RewardBreakdown(
        total=shaping_reward if reward_config.name == "shaping" else default_reward,
        default_reward=default_reward,
        shaping_reward=shaping_reward,
        cia_reward=jnp.where(cia_valid, cia_reward, jnp.float32(jnp.nan)),
        cia_scores=jnp.where(cia_valid, scores, jnp.float32(jnp.nan)),
        cia_valid=cia_valid,
        ria_reward=ria_reward,
        lwf_reward=lwf_reward,
        asf_reward=asf_reward,
        action_cost=action_cost,
        ria_count=jnp.sum(impact_hosts.astype(jnp.float32) * active),
        lwf_count=jnp.sum(green_lwf_hosts.astype(jnp.float32) * active),
        asf_count=jnp.sum(green_asf_hosts.astype(jnp.float32) * active),
    )


def compute_rewards(
    state: SimulatorState,
    const: SimulatorConst,
    impact_hosts: chex.Array,
    green_lwf_hosts: chex.Array,
    green_asf_hosts: chex.Array,
    blue_actions: chex.Array = None,
) -> chex.Array:
    """Compute blue team shared reward for this step."""
    return compute_reward_breakdown(
        state,
        const,
        impact_hosts,
        green_lwf_hosts,
        green_asf_hosts,
        blue_actions,
    ).total


def advance_mission_phase(state: SimulatorState, const: SimulatorConst) -> SimulatorState:
    """Update mission_phase based on current time step."""
    new_phase = jnp.int32(0)
    for p in range(1, const.phase_boundaries.shape[0]):
        new_phase = jnp.where(state.time >= const.phase_boundaries[p], jnp.int32(p), new_phase)
    return state.replace(mission_phase=new_phase)
