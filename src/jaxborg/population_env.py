"""Episode-stable learned/scripted Red dispatch with the joint policy API."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from jaxborg.env import ScenarioEnvState
from jaxborg.evaluation.jax_env_factory import make_jax_env, make_joint_jax_env
from jaxborg.opponent_population import OPPONENT_NAMES, OpponentPopulationSettings
from jaxborg.parity.fsm_red_env import FsmRedEnvState, FsmStepContext, _empty_extras_factory
from jaxborg.scenarios.cc4.topology_roles import assign_resilience_roles_from_const


@struct.dataclass
class PopulationEnvState:
    state: Any
    const: Any
    extras: dict
    opponent_id: jax.Array
    supplemental: jax.Array


class PopulationCC4Env:
    """Compose the existing joint and scripted environments without changing rules.

    With preservation enabled, N primary games have a fixed learned/scripted
    quota. Only the learned-Red shortfall is supplemented. Slot classes remain
    stable across resets, preserving recurrent trajectories; scripted subtypes
    are still sampled per episode. Topologies are sampled without replacement
    separately within each batch, so the original bank-size requirement holds.
    """

    def __init__(self, variant, settings: OpponentPopulationSettings, *, primary_envs=None, **kwargs):
        self.settings = settings
        self.primary_envs = primary_envs
        if settings.preserve_red_batch_size:
            if primary_envs is None or primary_envs < 1:
                raise ValueError("preserve_red_batch_size requires a positive primary_envs batch size")
            self.primary_learned = settings.primary_learned_envs(primary_envs)
            self.supplemental_envs = settings.supplemental_envs(primary_envs)
        self.joint = make_joint_jax_env(variant, **kwargs)
        self.scripted = {
            name: make_jax_env(
                replace(
                    variant,
                    red_agent=name,
                    resilience_roles=variant.resilience_roles or name.startswith("cia_"),
                    target_weight=10.0,
                ),
                **kwargs,
            )
            for name, percentage in zip(OPPONENT_NAMES[1:], settings.percentages[1:], strict=True)
            if percentage > 0
        }
        self.has_roles = variant.resilience_roles or any(name.startswith("cia_") for name in self.scripted)
        self._reset_fsm = next(iter(self.scripted.values()))

    def __getattr__(self, name):
        # Observations, action masks, spaces, and critic inputs retain their
        # existing joint interfaces and never expose population identity.
        return getattr(self.joint, name)

    def _wrap_reset(self, inner, key, supplemental=False, learned=None):
        opponent_key, extras_key = jax.random.split(key)
        if learned is None:
            opponent_id = jnp.where(supplemental, jnp.int32(0), self.settings.sample(opponent_key))
        else:
            opponent_id = jnp.where(learned, jnp.int32(0), self.settings.sample_scripted(opponent_key))
        inner = jax.lax.cond(opponent_id != 0, self._reset_fsm._strip_inactive_red_reset_knowledge, lambda s: s, inner)
        extras = _empty_extras_factory(extras_key, inner.const)
        if self.has_roles:
            extras = {"host_resilience_role": assign_resilience_roles_from_const(inner.const, extras_key)}
            # Reward shaping and role-targeted opponents must use the same
            # assignment from reset onward, including learned Red episodes.
            inner = inner.replace(state=inner.state.replace(host_resilience_role=extras["host_resilience_role"]))
        return PopulationEnvState(inner.state, inner.const, extras, opponent_id, jnp.asarray(supplemental))

    def reset(self, key):
        key_env, key_population = jax.random.split(key)
        _, inner = self.joint.reset(key_env)
        state = self._wrap_reset(inner, key_population)
        return self.get_obs(state), state

    def reset_at_topology(self, key, topology_index):
        key_env, key_population = jax.random.split(key)
        _, inner = self.joint.reset_at_topology(key_env, topology_index)
        state = self._wrap_reset(inner, key_population)
        return self.get_obs(state), state

    @partial(jax.jit, static_argnums=0)
    def reset_batch(self, keys, topology_key):
        split_keys = jax.vmap(jax.random.split)(keys)
        preserve = self.settings.preserve_red_batch_size
        sizes = (self.primary_envs, self.supplemental_envs) if preserve else (keys.shape[0],)
        if sum(sizes) != keys.shape[0]:
            raise ValueError("population batch must contain primary_envs plus the learned-Red shortfall")
        states = []
        start = 0
        for group, size in enumerate(sizes):
            if not size:
                continue
            part = slice(start, start + size)
            start += size
            _, inner = self.joint.reset_batch(split_keys[part, 0], jax.random.fold_in(topology_key, group))
            if preserve:
                learned = (jnp.arange(size) < self.primary_learned) if group == 0 else jnp.ones(size, jnp.bool_)
                states.append(
                    jax.vmap(lambda s, k, role: self._wrap_reset(s, k, group == 1, role))(
                        inner, split_keys[part, 1], learned
                    )
                )
            else:
                states.append(jax.vmap(self._wrap_reset)(inner, split_keys[part, 1]))
        state = jax.tree.map(lambda *xs: jnp.concatenate(xs), *states)
        return jax.vmap(self.get_obs)(state), state

    @partial(jax.jit, static_argnums=0)
    def step_env(self, key, state, actions):
        """Select opponent inputs, then simulate each environment only once.

        A vmapped switch over complete environment steps executes every
        branch. Keep only action selection inside the switch so the costly
        Blue/Green/Red simulation is shared by all population members.
        """

        def learned(_):
            key_translate, key_env = jax.random.split(key)
            inner = ScenarioEnvState(state.state, state.const)
            raw_actions = self.joint._translate_actions(key_translate, inner, actions)
            zeros = jnp.zeros(len(self.red_agents), dtype=jnp.int32)
            context = FsmStepContext(state.state, zeros, zeros, zeros, jnp.zeros(len(self.red_agents), dtype=jnp.bool_))
            return key_env, inner, raw_actions, context, jnp.asarray(True)

        def scripted_branch(env):
            def step(_):
                prepared = env.prepare_step(
                    key,
                    FsmRedEnvState(state.state, state.const, state.extras),
                    {name: jnp.asarray(actions[name], dtype=jnp.int32) for name in self.blue_agents},
                )
                return (*prepared, jnp.asarray(False))

            return step

        branches = [learned] + [
            scripted_branch(self.scripted[name]) if name in self.scripted else learned for name in OPPONENT_NAMES[1:]
        ]
        key_env, inner, raw_actions, context, is_learned = jax.lax.switch(state.opponent_id, branches, None)
        _, inner, rewards, dones, info = self.joint._env.step_env(
            key_env, inner, raw_actions, red_primary_session_only=is_learned
        )
        inner = jax.lax.cond(is_learned, lambda s: s, lambda s: self._reset_fsm.finish_step(s, context), inner)
        # Scripted Red rewards are placeholders masked out of PPO, including
        # when learned Red uses the non-zero-sum "damage" reward mode.
        rewards = {
            **rewards,
            **{name: jnp.where(is_learned, rewards[name], -rewards[self.blue_agents[0]]) for name in self.red_agents},
        }
        next_state = state.replace(state=inner.state, const=inner.const)
        return self.get_obs(next_state), next_state, rewards, dones, info

    def _reset_state(self, state, key):
        key_env, key_population = jax.random.split(key)
        inner = self.joint._env._reset_state(ScenarioEnvState(state.state, state.const), key_env)
        learned = state.opponent_id == 0 if self.settings.preserve_red_batch_size else None
        return self._wrap_reset(inner, key_population, state.supplemental, learned)

    @partial(jax.jit, static_argnums=0)
    def step(self, key, state, actions):
        key_step, key_reset = jax.random.split(key)
        obs, next_state, rewards, dones, info = self.step_env(key_step, state, actions)
        obs, next_state = jax.lax.cond(
            dones["__all__"],
            lambda _: self._reset_observation(next_state, key_reset),
            lambda _: (obs, next_state),
            None,
        )
        return obs, next_state, rewards, dones, info

    def _reset_observation(self, state, key):
        reset = self._reset_state(state, key)
        return self.get_obs(reset), reset

    @partial(jax.jit, static_argnums=0)
    def step_batch(self, keys, states, actions, topology_key=None):
        split_keys = jax.vmap(jax.random.split)(keys)
        obs, next_states, rewards, dones, info = jax.vmap(self.step_env)(split_keys[:, 0], states, actions)
        done = dones["__all__"]

        def reset_finished(_):
            if topology_key is None:
                reset_states = jax.vmap(self._reset_state)(next_states, split_keys[:, 1])
                reset_obs = jax.vmap(self.get_obs)(reset_states)
            else:
                reset_obs, reset_states = self.reset_batch(split_keys[:, 1], topology_key)

            def select(reset_value, step_value):
                mask = done.reshape(done.shape + (1,) * (step_value.ndim - done.ndim))
                return jnp.where(mask, reset_value, step_value)

            return jax.tree.map(select, (reset_obs, reset_states), (obs, next_states))

        obs, next_states = jax.lax.cond(jnp.any(done), reset_finished, lambda _: (obs, next_states), None)
        return obs, next_states, rewards, dones, info
