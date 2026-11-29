"""Blue policy variants with shared inputs, primitive weights and critic."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import orthogonal

from jaxborg.actions.encoding import (
    BLUE_ALLOW_TRAFFIC_END,
    BLUE_ANALYSE_END,
    BLUE_ANALYSE_START,
    BLUE_DECOY_END,
    BLUE_REMOVE_START,
    BLUE_RESTORE_END,
    BLUE_SLEEP,
)
from jaxborg.actions.masking import compute_blue_action_mask
from jaxborg.constants import BLUE_MAX_OBSERVED_SUBNETS, NUM_SUBNETS, OBS_VECTOR_HOSTS_PER_SUBNET
from jaxborg.observations import SUBNET_BLOCK_SIZE
from jaxborg.policies.categorical import Categorical

MASKED_LOGIT = -1.0e10


def recovery_actions():
    indices = jnp.arange(BLUE_ALLOW_TRAFFIC_END)
    return (indices >= BLUE_REMOVE_START) & (indices < BLUE_RESTORE_END)


def blue_mask(const, agent, state):
    available = compute_blue_action_mask(const, agent, state)
    indices = jnp.arange(available.shape[-1])
    return jnp.where(state.blue_pending_ticks[agent] > 0, indices == BLUE_SLEEP, available & (indices < BLUE_DECOY_END))


def has_process_alert(observation, available):
    # Resolve observed subnets from legal host slots so padded observations do not count.
    slot_shape = (BLUE_MAX_OBSERVED_SUBNETS, OBS_VECTOR_HOSTS_PER_SUBNET)
    hosts = available[..., BLUE_ANALYSE_START:BLUE_ANALYSE_END].reshape((*available.shape[:-1], *slot_shape))
    blocks = observation[..., 1 : 1 + BLUE_MAX_OBSERVED_SUBNETS * SUBNET_BLOCK_SIZE]
    blocks = blocks.reshape((*observation.shape[:-1], BLUE_MAX_OBSERVED_SUBNETS, SUBNET_BLOCK_SIZE))
    first = NUM_SUBNETS * 3
    processes = blocks[..., first : first + OBS_VECTOR_HOSTS_PER_SUBNET] > 0
    return (processes & hosts).any(axis=(-2, -1))


class BlueActorCritic(nn.Module):
    condition: str
    width: int

    @nn.compact
    def __call__(self, observation, available=None):
        hidden = nn.tanh(nn.Dense(self.width, kernel_init=orthogonal(2**0.5), name="input")(observation))
        hidden = nn.tanh(nn.Dense(self.width, kernel_init=orthogonal(2**0.5), name="hidden")(hidden))
        primitive = nn.Dense(BLUE_ALLOW_TRAFFIC_END, kernel_init=orthogonal(0.01), name="primitive")(hidden)
        value = nn.Dense(1, kernel_init=orthogonal(1.0), name="critic")(hidden).squeeze(-1)
        if available is None:
            available = jnp.broadcast_to(jnp.arange(primitive.shape[-1]) < BLUE_DECOY_END, primitive.shape)
        legal = jnp.asarray(available, dtype=bool)

        if self.condition == "flat":
            return Categorical(jnp.where(legal, primitive, MASKED_LOGIT)), value

        recovery = recovery_actions()
        grouped = jnp.stack((legal & ~recovery, legal & recovery), axis=-2)
        available_skills = grouped.any(axis=-1)
        if self.condition == "learned_router":
            router = nn.Dense(2, kernel_init=orthogonal(0.01), name="router")(hidden)
        elif self.condition == "alert_router":
            alert = has_process_alert(observation, legal)
            preferred = jnp.where(available_skills[..., 1], alert, False)
            router = jnp.where(jax.nn.one_hot(preferred.astype(jnp.int32), 2, dtype=bool), 0.0, MASKED_LOGIT)
        else:
            raise ValueError(f"Unknown Blue policy condition {self.condition}")

        log_route = jax.nn.log_softmax(jnp.where(available_skills, router, MASKED_LOGIT))
        log_skill = jax.nn.log_softmax(jnp.where(grouped, primitive[..., None, :], MASKED_LOGIT), axis=-1)
        joint = log_skill + log_route[..., :, None]
        logits = jnp.where(recovery, joint[..., 1, :], joint[..., 0, :])
        return Categorical(jnp.where(legal, logits, MASKED_LOGIT)), value
