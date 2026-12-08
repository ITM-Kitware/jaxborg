"""Raw finite-horizon constraint accounting, independent of replicated team rewards."""

import jax
import jax.numpy as jnp
from flax import struct


@struct.dataclass
class ConstraintState:
    multiplier: jax.Array
    episode_returns: jax.Array
    episode_lengths: jax.Array
    completed_episodes: jax.Array
    reference_steps: jax.Array
    learning_steps: jax.Array


def initial_constraint_state(settings, num_envs):
    return ConstraintState(
        jnp.float32(settings.initial_multiplier),
        jnp.zeros(num_envs),
        jnp.zeros(num_envs, jnp.int32),
        jnp.int32(0),
        jnp.int32(0),
        jnp.int32(0),
    )


def constraint_step(state, default_reward, done, reference_mask, floor, horizon):
    """Consume one reward per environment; only completed reference episodes count."""
    returns = state.episode_returns + default_reward
    lengths = state.episode_lengths + 1
    complete = done & reference_mask
    count = complete.sum()
    stats = jnp.stack(
        (
            count,
            jnp.where(complete, returns / horizon, 0).sum(),
            jnp.where(complete, returns < floor, False).sum(),
        )
    )
    state = state.replace(
        episode_returns=jnp.where(done, 0, returns),
        episode_lengths=jnp.where(done, 0, lengths),
        completed_episodes=state.completed_episodes + count,
        reference_steps=state.reference_steps + reference_mask.sum(),
        learning_steps=state.learning_steps + (~reference_mask).sum(),
    )
    return state, stats


def update_multiplier(state, stats, settings, floor, horizon):
    count, total_g, violations = stats
    mean_g = total_g / jnp.maximum(count, 1)
    residual = floor / horizon - mean_g  # Positive means the floor was violated.
    candidate = jnp.maximum(0, state.multiplier + settings.dual_lr * residual)
    if settings.multiplier_cap is not None:
        candidate = jnp.minimum(candidate, settings.multiplier_cap)
    if settings.multiplier_mode == "adaptive":
        state = state.replace(multiplier=jnp.where(count > 0, candidate, state.multiplier))
    return state, {
        "multiplier": state.multiplier,
        "reference_episodes": count,
        "reference_return": jnp.where(count > 0, mean_g * horizon, jnp.nan),
        "floor": jnp.float32(floor),
        "floor_residual": jnp.where(count > 0, residual * horizon, jnp.nan),
        "violation_frequency": jnp.where(count > 0, violations / jnp.maximum(count, 1), jnp.nan),
        "cap_saturated": jnp.asarray(False)
        if settings.multiplier_cap is None
        else state.multiplier >= settings.multiplier_cap,
        "reference_steps_total": state.reference_steps,
        "learning_steps_total": state.learning_steps,
        "simulation_steps_total": state.reference_steps + state.learning_steps,
    }
