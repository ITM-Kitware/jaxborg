"""Scripted training opponents with the same observation/critic API as cotraining."""

from functools import partial

import jax
import jax.numpy as jnp

from jaxborg.opponent_population import OpponentPopulationSettings
from jaxborg.population_env import PopulationCC4Env


class BlueOnlyCC4Env(PopulationCC4Env):
    """Train against FSM with optional slots for the constraint's reward estimate.

    This reuses action dispatch, not population training: there is no opponent
    sampling, extra rollout batch, or Red optimizer update. Reference slots
    use FSM too when configured, or frozen learned actions from the trainer.
    """

    def __init__(self, variant, *, scripted_red="fsm", reference_envs=0, reference_opponent="learned", **kwargs):
        if scripted_red != "fsm":
            raise ValueError("Blue-only alignment currently supports scripted_red: fsm")
        self.reference_envs = reference_envs
        if reference_opponent not in ("learned", "fsm"):
            raise ValueError("reference_opponent must be learned or fsm")
        self.reference_opponent = reference_opponent
        super().__init__(variant, OpponentPopulationSettings((0.0, 100.0, 0.0, 0.0, 0.0)), **kwargs)

    @partial(jax.jit, static_argnums=0)
    def reset_batch(self, keys, topology_key):
        if not 0 <= self.reference_envs < keys.shape[0]:
            raise ValueError("reference_envs must leave at least one FSM training environment")
        split_keys = jax.vmap(jax.random.split)(keys)
        _, inner = self.joint.reset_batch(split_keys[:, 0], topology_key)
        reference = jnp.arange(keys.shape[0]) >= keys.shape[0] - self.reference_envs
        if self.reference_opponent == "fsm":
            reference = jnp.zeros_like(reference)
        state = jax.vmap(self._wrap_reset)(inner, split_keys[:, 1], reference)
        return jax.vmap(self.get_obs)(state), state
