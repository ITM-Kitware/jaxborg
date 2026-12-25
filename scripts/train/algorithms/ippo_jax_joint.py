"""Dual-team PPO helpers for IPPO and MAPPO in the JAX CC4 environment.

This module deliberately sits beside :mod:`ippo_jax` instead of replacing its
legacy Blue-vs-FSM rollout.  A joint rollout is selected only when a learned
Red policy is present.  Blue and Red share parameters within their own team,
but never share a network, optimizer, reward normalizer, or PPO batch.
"""

from __future__ import annotations

from typing import Any, Mapping, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState

from jaxborg.adaptive_updates import AdaptiveUpdateSettings, adaptive_red_update
from jaxborg.alignment_config import AlignmentConstraint
from jaxborg.constrained_alignment import constraint_step, initial_constraint_state, update_multiplier
from jaxborg.evaluation.jax_env_factory import make_joint_jax_env
from jaxborg.opponent_population import OPPONENT_NAMES, OpponentPopulationSettings
from jaxborg.policies import (
    has_centralized_critic,
    init_policy_params,
    initial_carry,
    is_recurrent,
    policy_from_arch,
    policy_sequence,
    policy_step,
)
from jaxborg.population_env import PopulationCC4Env
from jaxborg.reward_config import RewardConfig
from jaxborg.training_topology_sampling import validate_training_topology_coverage

TEAMS = ("blue", "red")

# Stock payoff components; CIA shaping is reported separately below.
REWARD_COMPONENTS = ("reward_ria", "reward_lwf", "reward_asf", "action_cost")
REWARD_METRICS = REWARD_COMPONENTS + (
    "reward_default",
    "reward_shaping",
    "reward_cia",
    "reward_cia_c",
    "reward_cia_i",
    "reward_cia_a",
)
# Unsigned game outcomes shared by both teams.
GAME_COUNTERS = ("impact_count", "green_lwf_count", "green_asf_count")


class TeamTransition(NamedTuple):
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    avail_actions: jax.Array
    actor_mask: jax.Array
    critic_mask: jax.Array
    # Recurrent policies only: the hidden state was zeroed before this row was
    # acted on. Kept beside ``done`` rather than derived from it because the
    # two differ for Red -- ``done`` is real termination, while a sequence also
    # restarts when a dormant Red agent is revived by session reassignment.
    # ``None`` for feedforward archs, which have no hidden state to reset.
    reset: jax.Array | None = None
    # MAPPO only: world state from the same pre-step state as obs/value.
    critic_obs: jax.Array | None = None
    # Population membership, independent of Red dormancy / action availability.
    sample_mask: jax.Array | None = None
    # Constraint Blue: critic head 0 = current Red attribute, 1 = reference default.
    value_head: jax.Array | None = None
    policy_weight: jax.Array | None = None
    actor_normalizer: jax.Array | None = None
    critic_normalizer: jax.Array | None = None


class PopulationTrainState(TrainState):
    # Empty minibatches need not advance Adam, so step no longer counts PPOs.
    ppo_updates: jax.Array


class RewardNormState(NamedTuple):
    returns: jax.Array
    mean: jax.Array
    var: jax.Array
    count: jax.Array


def initial_reward_norm_state(num_envs: int) -> RewardNormState:
    return RewardNormState(
        returns=jnp.zeros(num_envs, dtype=jnp.float32),
        mean=jnp.zeros((), dtype=jnp.float32),
        var=jnp.ones((), dtype=jnp.float32),
        count=jnp.array(1e-4, dtype=jnp.float32),
    )


def next_sequence_reset(team: str, episode_done: jax.Array, active_before: jax.Array | None) -> jax.Array:
    """Whether the *next* row opens a new sequence for a recurrent policy.

    Blue never goes dormant, so only termination restarts its sequence. A Red
    agent that loses every session is revived later by session reassignment on
    a different foothold: the hidden state its predecessor built describes a
    part of the network it no longer has access to, so that is misinformation
    rather than context. Keyed on the *previous* step's activity so the first
    live row after a gap is the one that starts blank -- keying it on the
    current step would carry the pre-eviction state across the gap.

    Kept out of ``done``: ``done`` is real termination and must stay that way
    for ``compute_gae`` to bootstrap Red's credit across a dormancy gap.
    """
    done = episode_done > 0
    if team == "blue":
        return done
    if active_before is None:
        raise ValueError("red's sequence reset needs the pre-step activity mask")
    return done | ~active_before


def _masked_mean(value: jax.Array, mask: jax.Array) -> jax.Array:
    weight = mask.astype(jnp.float32)
    return jnp.sum(value * weight) / jnp.maximum(weight.sum(), 1.0)


def _masked_normalize(value: jax.Array, mask: jax.Array) -> jax.Array:
    mean = _masked_mean(value, mask)
    var = _masked_mean(jnp.square(value - mean), mask)
    return (value - mean) / (jnp.sqrt(var) + 1e-8)


def _masked_value_loss(
    value: jax.Array,
    old_value: jax.Array,
    targets: jax.Array,
    mask: jax.Array,
    clip_eps: float,
    clip_value_loss: bool,
) -> jax.Array:
    losses = jnp.square(value - targets)
    if clip_value_loss:
        clipped = old_value + (value - old_value).clip(-clip_eps, clip_eps)
        losses = jnp.maximum(losses, jnp.square(clipped - targets))
    return 0.5 * _masked_mean(losses, mask)


def _normalize_reward(
    reward: jax.Array,
    done: jax.Array,
    state: RewardNormState,
    config: Mapping[str, Any],
    sample_mask: jax.Array | None = None,
) -> tuple[jax.Array, RewardNormState]:
    """Normalize a scalar team payoff across vectorized environments."""
    if sample_mask is not None:
        reward = jnp.where(sample_mask, reward, 0.0)
    if not bool(config.get("NORM_REWARDS", False)):
        return reward * float(config.get("REWARD_SCALE", 1.0)), state

    new_returns = state.returns * float(config["GAMMA"]) + reward
    batch_mean = jnp.mean(new_returns)
    batch_var = jnp.var(new_returns)
    batch_count = jnp.asarray(reward.shape[0], dtype=jnp.float32)
    if sample_mask is not None:
        batch_count = sample_mask.astype(jnp.float32).sum()
        batch_mean = _masked_mean(new_returns, sample_mask)
        batch_var = _masked_mean(jnp.square(new_returns - batch_mean), sample_mask)
    delta = batch_mean - state.mean
    total_count = state.count + batch_count
    new_mean = state.mean + delta * batch_count / total_count
    m_a = state.var * state.count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + jnp.square(delta) * state.count * batch_count / total_count
    new_var = m2 / total_count
    if sample_mask is not None:
        # Avoid even roundoff changes to stored moments on an all-scripted
        # tick. There is no observation of the learned Red reward process.
        new_mean = jnp.where(batch_count > 0, new_mean, state.mean)
        new_var = jnp.where(batch_count > 0, new_var, state.var)
    scaled = jnp.clip(reward / (jnp.sqrt(new_var) + 1e-8), -10.0, 10.0)
    next_returns = new_returns * (1.0 - done.astype(jnp.float32))
    if sample_mask is not None:
        next_returns = jnp.where(sample_mask, next_returns, 0.0)
    next_state = RewardNormState(next_returns, new_mean, new_var, total_count)
    return scaled * float(config.get("REWARD_SCALE", 1.0)), next_state


def _make_optimizer(config: Mapping[str, Any]):
    if bool(config.get("ANNEAL_LR", False)):
        num_updates = max(1, int(config["NUM_UPDATES"]) // int(config.get("UPDATE_EVERY", 1)))
        steps_per_update = int(config["NUM_MINIBATCHES"]) * int(config["UPDATE_EPOCHS"])

        def schedule(count):
            update = count // steps_per_update
            return float(config["LR"]) * (1.0 - update / num_updates)

        return optax.adam(schedule, eps=1e-5)
    return optax.adam(float(config["LR"]), eps=1e-5)


def compute_gae(
    traj: TeamTransition,
    last_value: jax.Array,
    *,
    gamma: float,
    gae_lambda: float,
) -> tuple[jax.Array, jax.Array]:
    """Semi-MDP GAE for teams whose agents go dormant mid-episode.

    ``critic_mask`` marks the rows where the agent is live and its value head
    is a trained sample.  A Red agent that loses every session goes dormant and
    is later revived by session reassignment, so dormancy is a gap inside one
    episode, not a terminal state.  Rows in a gap therefore:

    * contribute no advantage of their own (they are not decision points),
    * accumulate the team payoff into the bootstrap so the preceding live row
      sees what the gap earned, and
    * never leak their own value head into the bootstrap, because that head is
      excluded from the value loss and so is never trained.

    ``done`` must mark real episode termination only. Folding dormancy into it
    asserts a zero continuation value and hides every reward that lands after a
    Red eviction, which trains Red to be myopic.

    Teams whose ``critic_mask`` is all ones (Blue) reduce exactly to textbook
    GAE. Returns ``(advantages, targets)``.
    """

    def gae_step(carry, transition):
        gae, bootstrap = carry
        alive = 1.0 - transition.done
        live = transition.critic_mask
        carried = gamma * gae_lambda * alive * gae
        delta = transition.reward + gamma * bootstrap * alive - transition.value
        # Live rows emit a TD error; gap rows only decay what follows them, so
        # credit still crosses the gap discounted by its true length.
        gae = jnp.where(live > 0, delta + carried, carried)
        # A gap row hands back the payoff it collected instead of its own value.
        bootstrap = jnp.where(live > 0, transition.value, transition.reward + gamma * bootstrap * alive)
        return (gae, bootstrap), gae * live

    _, advantages = jax.lax.scan(
        gae_step,
        (jnp.zeros_like(last_value), last_value),
        traj,
        reverse=True,
        unroll=8,
    )
    return advantages, advantages + traj.value


def _make_team_updater(network, config: Mapping[str, Any]):
    """Create one PPO update function for one homogeneous team batch."""

    gamma = float(config["GAMMA"])
    gae_lambda = float(config["GAE_LAMBDA"])
    clip_eps = float(config["CLIP_EPS"])
    vf_coef = float(config["VF_COEF"])
    ent_coef = float(config["ENT_COEF"])
    max_grad_norm = float(config["MAX_GRAD_NORM"])
    clip_value_loss = bool(config.get("CLIP_VALUE_LOSS", False))
    num_minibatches = int(config["NUM_MINIBATCHES"])
    update_epochs = int(config["UPDATE_EPOCHS"])
    recurrent = is_recurrent(network)
    centralized = has_centralized_critic(network)

    def ppo_objective(pi, value, transitions, gae, targets):
        """Shared loss body. Every reduction is a mask-weighted mean, so it is
        indifferent to whether the batch is flat rows or (time, sequence)."""
        if transitions.value_head is not None:
            selected_value = jnp.take_along_axis(value, transitions.value_head[..., None], axis=-1)[..., 0]
            # Two means, irrespective of the rollout allocation. Never whiten
            # these advantages independently: lambda is in raw X/G units.
            results = []
            for source in (0, 1):
                mask = transitions.value_head == source
                source_transitions = transitions._replace(
                    actor_mask=transitions.actor_mask * mask,
                    critic_mask=transitions.critic_mask * mask,
                    value_head=None,
                    policy_weight=None,
                )
                _, metrics = ppo_objective(pi, selected_value, source_transitions, gae, targets)
                weight = _masked_mean(transitions.policy_weight, mask)
                actor_scale = jnp.mean(transitions.actor_mask * mask) * _masked_mean(transitions.actor_normalizer, mask)
                critic_scale = jnp.mean(transitions.critic_mask * mask) * _masked_mean(
                    transitions.critic_normalizer, mask
                )
                results.append((metrics, weight, actor_scale, critic_scale))
            actor = sum(m["actor_loss"] * weight * scale for m, weight, scale, _ in results)
            critic = sum(m["critic_loss"] * scale for m, _, _, scale in results)
            entropy = sum(m["entropy"] * scale for m, _, scale, _ in results) / 2
            metrics = {key: sum(m[key] * scale for m, _, scale, _ in results) / 2 for key in results[0][0]}
            total = actor + vf_coef * critic - ent_coef * entropy
            metrics.update(total_loss=total, actor_loss=actor, critic_loss=critic, entropy=entropy)
            return total, metrics
        log_prob = pi.log_prob(transitions.action)
        ratio = jnp.exp(log_prob - transitions.log_prob)
        log_ratio = log_prob - transitions.log_prob
        actor_mask = transitions.actor_mask
        actor_loss = -_masked_mean(
            jnp.minimum(
                ratio * gae,
                jnp.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * gae,
            ),
            actor_mask,
        )
        entropy = _masked_mean(pi.entropy(), actor_mask)
        value_loss = _masked_value_loss(
            value,
            transitions.value,
            targets,
            transitions.critic_mask,
            clip_eps,
            clip_value_loss,
        )
        approx_kl = _masked_mean((ratio - 1.0) - log_ratio, actor_mask)
        clip_frac = _masked_mean((jnp.abs(ratio - 1.0) > clip_eps).astype(jnp.float32), actor_mask)
        target_mean = _masked_mean(targets, transitions.critic_mask)
        target_var = _masked_mean(jnp.square(targets - target_mean), transitions.critic_mask)
        residual = targets - value
        residual_mean = _masked_mean(residual, transitions.critic_mask)
        residual_var = _masked_mean(jnp.square(residual - residual_mean), transitions.critic_mask)
        explained_var = jnp.where(target_var > 0, 1.0 - residual_var / target_var, 0.0)
        total = actor_loss + vf_coef * value_loss - ent_coef * entropy
        aux = {
            "total_loss": total,
            "actor_loss": actor_loss,
            "critic_loss": value_loss,
            "entropy": entropy,
            "approx_kl": approx_kl,
            "clip_frac": clip_frac,
            "explained_var": explained_var,
        }
        return total, aux

    def apply_gradients(train_state, loss_fn, params):
        (loss, metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        del loss
        pre_clip = optax.global_norm(grads)
        if centralized:
            # JaxMARL MAPPO clips actor and critic independently. Adam's
            # elementwise moments stay separate in our combined parameter tree;
            # retaining one TrainState keeps the existing bundle ABI intact.
            norms = {
                role: optax.global_norm({k: v for k, v in grads["params"].items() if k.startswith(role + "_")})
                for role in ("actor", "critic")
            }
            scales = {role: jnp.minimum(1.0, max_grad_norm / (norm + 1e-8)) for role, norm in norms.items()}
            grads = jax.tree.map_with_path(lambda path, g: g * scales[path[1].key.split("_", 1)[0]], grads)
        else:
            scale = jnp.minimum(1.0, max_grad_norm / (pre_clip + 1e-8))
            grads = jax.tree.map(lambda x: x * scale, grads)
        metrics["pre_clip_grad_norm"] = pre_clip
        metrics["grad_norm"] = optax.global_norm(grads)
        return train_state.apply_gradients(grads=grads), metrics

    def apply_minibatch(train_state, loss_fn, transitions):
        if not config.get("MASK_EMPTY_MINIBATCHES", False):
            return apply_gradients(train_state, loss_fn, train_state.params)
        empty = dict.fromkeys(
            (
                "total_loss",
                "actor_loss",
                "critic_loss",
                "entropy",
                "approx_kl",
                "clip_frac",
                "explained_var",
                "pre_clip_grad_norm",
                "grad_norm",
            ),
            jnp.float32(0),
        )
        available = jnp.any(transitions.actor_mask > 0) | jnp.any(transitions.critic_mask > 0)
        return jax.lax.cond(
            available,
            lambda state: apply_gradients(state, loss_fn, state.params),
            lambda state: (state, empty),
            train_state,
        )

    def flat_epoch(carry, batch):
        """Feedforward layout: every (t, env, agent) row is an independent sample."""
        flat_batch, flat_advantages, flat_targets, batch_size = batch
        train_state, rng = carry
        rng, perm_key = jax.random.split(rng)
        permutation = jax.random.permutation(perm_key, batch_size)
        shuffled = (
            jax.tree.map(lambda x: jnp.take(x, permutation, axis=0), flat_batch),
            jnp.take(flat_advantages, permutation, axis=0),
            jnp.take(flat_targets, permutation, axis=0),
        )
        minibatches = jax.tree.map(
            lambda x: x.reshape((num_minibatches, -1) + x.shape[1:]),
            shuffled,
        )

        def minibatch_step(train_state, minibatch):
            transitions, gae, batch_targets = minibatch

            def loss_fn(params):
                pi, value, _ = policy_step(
                    network, params, transitions.obs, transitions.avail_actions, critic_obs=transitions.critic_obs
                )
                return ppo_objective(pi, value, transitions, gae, batch_targets)

            return apply_minibatch(train_state, loss_fn, transitions)

        train_state, metrics = jax.lax.scan(minibatch_step, train_state, minibatches)
        return (train_state, rng), metrics

    def sequence_epoch(carry, batch):
        """Recurrent layout: a minibatch is whole trajectories, time axis intact.

        Shuffling rows would destroy the order the hidden state is defined by,
        so the permutation is over sequences (env x agent) and each minibatch is
        replayed from the hidden state its window began with.
        """
        seq_batch, seq_advantages, seq_targets, carry_batch, num_sequences = batch
        train_state, rng = carry
        rng, perm_key = jax.random.split(rng)
        permutation = jax.random.permutation(perm_key, num_sequences)
        shuffled = jax.tree.map(
            lambda x: jnp.take(x, permutation, axis=1),
            (seq_batch, seq_advantages, seq_targets, carry_batch),
        )
        minibatches = jax.tree.map(
            lambda x: jnp.swapaxes(x.reshape((x.shape[0], num_minibatches, -1) + x.shape[2:]), 0, 1),
            shuffled,
        )

        def minibatch_step(train_state, minibatch):
            transitions, gae, batch_targets, init_carry = minibatch
            # The leading axis of 1 exists only so the carry rides the same
            # take/reshape as the time-major arrays; drop it before the replay.
            init_carry = jax.tree.map(lambda leaf: leaf[0], init_carry)

            def loss_fn(params):
                pi, value, _ = policy_sequence(
                    network,
                    params,
                    transitions.obs,
                    transitions.avail_actions,
                    carry=init_carry,
                    reset=transitions.reset,
                    critic_obs=transitions.critic_obs,
                )
                return ppo_objective(pi, value, transitions, gae, batch_targets)

            return apply_minibatch(train_state, loss_fn, transitions)

        train_state, metrics = jax.lax.scan(minibatch_step, train_state, minibatches)
        return (train_state, rng), metrics

    def update(train_state, traj, last_value, rng, init_carry=None):
        if centralized and traj.critic_obs is None:
            raise ValueError("MAPPO updates require stored critic_obs; actor-only inference is for evaluation")
        if recurrent and init_carry is None:
            raise ValueError("a recurrent team updater needs the hidden state the rollout window started from")
        lambdas = gae_lambda
        if traj.value_head is not None:
            lambdas = jnp.where(traj.value_head[0] == 1, config["REFERENCE_GAE_LAMBDA"], gae_lambda)

            # Normalize using the whole rollout, not the random minibatch.
            # This remains unbiased even if a minibatch contains only one source.
            def source_normalizer(mask):
                counts = jnp.stack([jnp.sum(mask * (traj.value_head == source)) for source in (0, 1)])
                return mask.size / jnp.maximum(counts[traj.value_head], 1)

            traj = traj._replace(
                actor_normalizer=source_normalizer(traj.actor_mask),
                critic_normalizer=source_normalizer(traj.critic_mask),
            )
        advantages, targets = compute_gae(traj, last_value, gamma=gamma, gae_lambda=lambdas)
        if config.get("NORMALIZE_ADVANTAGES", True):
            advantages = _masked_normalize(advantages, traj.actor_mask)

        if recurrent:
            # T x E x A -> T x (E*A): one sequence per (env, agent), time intact.
            num_sequences = int(traj.action.shape[1] * traj.action.shape[2])
            if num_sequences % num_minibatches != 0:
                raise ValueError(
                    f"recurrent minibatching splits sequences, not rows: env x agent ({num_sequences}) "
                    f"must be divisible by NUM_MINIBATCHES ({num_minibatches})"
                )
            to_sequences = lambda x: x.reshape((x.shape[0], num_sequences) + x.shape[3:])  # noqa: E731
            batch = (
                jax.tree.map(to_sequences, traj),
                to_sequences(advantages),
                to_sequences(targets),
                jax.tree.map(lambda leaf: leaf[None], init_carry),
                num_sequences,
            )
            epoch_step = sequence_epoch
        else:
            # T x E x A -> one independent-IPPO sample axis.
            batch_size = traj.action.size
            if batch_size % num_minibatches != 0:
                raise ValueError(f"team batch ({batch_size}) must be divisible by NUM_MINIBATCHES ({num_minibatches})")
            batch = (
                jax.tree.map(lambda x: x.reshape((batch_size,) + x.shape[3:]), traj),
                advantages.reshape(batch_size),
                targets.reshape(batch_size),
                batch_size,
            )
            epoch_step = flat_epoch

        (train_state, rng), metrics = jax.lax.scan(
            lambda carry, _: epoch_step(carry, batch),
            (train_state, rng),
            None,
            update_epochs,
        )
        if isinstance(train_state, PopulationTrainState):
            train_state = train_state.replace(ppo_updates=train_state.ppo_updates + 1)
        return train_state, rng, jax.tree.map(lambda x: x.mean(), metrics)

    return update


def make_joint_train(
    team_configs: Mapping[str, dict[str, Any]],
    networks: Mapping[str, Any],
    *,
    trainable_teams: tuple[str, ...],
    initial_params: Mapping[str, Any] | None = None,
    use_batched_reset: bool = True,
):
    """Build the joint environment and a JIT'd rollout/update function.

    Both network forward passes happen before the single call to ``env.step``.
    Frozen policies still participate in inference, but their PPO updater is
    omitted and their parameters therefore remain byte-identical.
    UPDATE_EVERY schedules a team's PPO update on every Nth joint rollout;
    skipped trajectories are discarded. Pass a zero-based update_idx to the
    returned function when using an interval greater than one.

    ADAPTIVE_UPDATES overrides Red's interval after the configured warmup.
    When enabled, pass adaptive_state and update_idx; the returned tuple has
    the next adaptive_state as its seventh element. Ordinary runs retain the
    original six-element result.
    """

    if set(team_configs) != set(TEAMS) or set(networks) != set(TEAMS):
        raise ValueError("joint training requires Blue and Red policy runtimes")
    if not trainable_teams or not set(trainable_teams) <= set(TEAMS):
        raise ValueError(f"invalid trainable teams: {trainable_teams}")
    for team, network in networks.items():
        if has_centralized_critic(network) and network.team != team:
            raise ValueError(f"{team} MAPPO policy requires arch.team: {team}")

    base = team_configs[trainable_teams[0]]
    num_envs = int(base["NUM_ENVS"])
    num_steps = int(base["NUM_STEPS"])
    raw_constraint = base.get("ALIGNMENT_CONSTRAINT")
    constraint = AlignmentConstraint(**raw_constraint) if raw_constraint is not None else None
    scripted_red = base.get("SCRIPTED_RED")
    if scripted_red is not None and (scripted_red != "fsm" or trainable_teams != ("blue",)):
        raise ValueError("SCRIPTED_RED=fsm requires only Blue training")
    references = tuple(base.get("REFERENCE_POLICIES", ()))
    reference_networks = tuple(policy_from_arch(entry.arch, action_dim=entry.action_dim) for entry in references)
    reference_mask = None
    learned_reference = constraint is not None and constraint.reference_opponent == "learned"
    if constraint is not None:
        if (set(trainable_teams) != set(TEAMS) and scripted_red is None) or (learned_reference and not references):
            raise ValueError(
                "constraint alignment requires both teams or scripted Red, and a validated frozen reference pool"
            )
        if not learned_reference and (scripted_red != "fsm" or trainable_teams != ("blue",) or references):
            raise ValueError("FSM references require Blue-only FSM training and no learned reference policies")
        if base.get("OPPONENT_POPULATION") or base.get("ADAPTIVE_UPDATES"):
            raise ValueError("constraint alignment cannot combine populations or adaptive Red gating")
        if getattr(networks["blue"], "value_heads", 1) != 2:
            raise ValueError("constraint Blue requires value_heads: 2")
        if num_steps != base["TRAIN_VARIANT"].num_steps:
            raise ValueError("constraint rollout length must equal the finite episode horizon")
        for cfg in team_configs.values():
            if cfg["GAMMA"] != 1 or cfg.get("NORM_REWARDS") or cfg.get("REWARD_SCALE", 1) != 1:
                raise ValueError("constraint signals require gamma=1 and unnormalized, unscaled rewards")
        reference_count = constraint.reference_envs(num_envs)
        reference_mask = jnp.arange(num_envs) >= num_envs - reference_count
        reference_weights = jnp.asarray(base.get("REFERENCE_WEIGHTS", ()))
        floor = float(base["REFERENCE_FLOOR"])
    population = OpponentPopulationSettings.from_config(base.get("OPPONENT_POPULATION"))
    if population is not None and set(trainable_teams) != set(TEAMS):
        if trainable_teams != ("blue",) or scripted_red != "fsm" or population.percentages[0] != 0:
            raise ValueError("OPPONENT_POPULATION requires both teams or Blue with an entirely scripted population")
        if population.preserve_red_batch_size:
            raise ValueError("Blue-only populations require preserve_red_batch_size: false")
    if any(cfg.get("OPPONENT_POPULATION") != base.get("OPPONENT_POPULATION") for cfg in team_configs.values()):
        raise ValueError("both teams must share OPPONENT_POPULATION")
    # Preserve the exact legacy environment, keys and updater for a pure
    # cotrained population, including when preservation was requested.
    population = population if population is not None and population.mixed else None
    preserve_red_batch = population is not None and population.preserve_red_batch_size
    rollout_envs = num_envs + (population.supplemental_envs(num_envs) if population is not None else 0)
    # Reuse learned primary games, then fill the shortfall with supplemental
    # games. Stable slot identities keep each gathered LSTM sequence intact.
    red_indices = (
        jnp.concatenate((jnp.arange(population.primary_learned_envs(num_envs)), jnp.arange(num_envs, rollout_envs)))
        if preserve_red_batch
        else slice(0, num_envs)
    )
    frozen = tuple(base.get("FROZEN_RED_WEIGHTS", ()))
    if frozen:
        if (
            trainable_teams != TEAMS
            or constraint
            or population
            or base.get("ADAPTIVE_UPDATES")
            or is_recurrent(networks["red"])
            or has_centralized_critic(networks["red"])
            or num_envs % (2 * len(frozen))
            or num_steps != base["TRAIN_VARIANT"].num_steps
        ):
            raise ValueError("Frozen mixtures require full episodes, feedforward IPPO Red and equal frozen quotas")
        # Only the middle half-batch uses fixed policies. Neither its actions nor
        # its returns enter the learning Red's optimizer or reward normalization.
        half = num_envs // 2
        rollout_envs = num_envs + half
        red_indices = jnp.concatenate((jnp.arange(half), jnp.arange(num_envs, rollout_envs)))
    team_slices = {
        "blue": slice(0, num_envs),
        "red": red_indices,
    }
    topology_bank = tuple(base.get("TOPOLOGY_BANK") or ())
    if topology_bank:
        validate_training_topology_coverage(len(topology_bank), num_envs)
    update_intervals = {}
    for team, cfg in team_configs.items():
        interval = cfg.get("UPDATE_EVERY", 1)
        if isinstance(interval, bool) or not isinstance(interval, int) or interval < 1:
            raise ValueError(f"{team} UPDATE_EVERY must be a positive integer")
        update_intervals[team] = interval
        if int(cfg["NUM_ENVS"]) != num_envs or int(cfg["NUM_STEPS"]) != num_steps:
            raise ValueError(f"{team} must share NUM_ENVS and NUM_STEPS in a joint rollout")
        if tuple(cfg.get("TOPOLOGY_BANK") or ()) != topology_bank:
            raise ValueError(f"{team} must share TOPOLOGY_BANK in a joint rollout")
        cfg["NUM_UPDATES"] = int(cfg["TOTAL_TIMESTEPS"]) // (num_envs * num_steps)

    adaptive_settings = AdaptiveUpdateSettings.from_config(base.get("ADAPTIVE_UPDATES"))
    if adaptive_settings is not None:
        if set(trainable_teams) != set(TEAMS) or update_intervals["blue"] != 1:
            raise ValueError("ADAPTIVE_UPDATES requires both teams training and Blue updating every rollout")
        if bool(team_configs["red"].get("ANNEAL_LR", False)):
            raise ValueError("ADAPTIVE_UPDATES requires constant Red learning rate (ANNEAL_LR: False)")
    if any(cfg.get("ADAPTIVE_UPDATES") != base.get("ADAPTIVE_UPDATES") for cfg in team_configs.values()):
        raise ValueError("both teams must share ADAPTIVE_UPDATES")

    env_factory = (
        make_joint_jax_env
        if population is None
        else lambda variant, **kw: PopulationCC4Env(variant, population, primary_envs=num_envs, **kw)
    )
    if scripted_red is not None and population is None:
        from jaxborg.blue_only_env import BlueOnlyCC4Env

        def env_factory(variant, **kw):
            return BlueOnlyCC4Env(
                variant,
                scripted_red=scripted_red,
                reference_envs=constraint.reference_envs(num_envs) if constraint is not None else 0,
                reference_opponent=constraint.reference_opponent if constraint is not None else "learned",
                **kw,
            )

    env = env_factory(
        base["TRAIN_VARIANT"],
        topology_mode=base.get("TOPOLOGY_MODE", "generative"),
        training_mode=bool(base.get("TRAINING_MODE", True)),
        topology_path=list(topology_bank) if topology_bank else None,
        reward_config=base.get("REWARD_CONFIG", RewardConfig()),
    )
    agents = {
        "blue": tuple(env.blue_agents),
        "red": tuple(env.red_agents),
    }
    num_agents = {team: len(names) for team, names in agents.items()}
    if topology_bank and num_envs > 1 and (not hasattr(env, "reset_batch") or not hasattr(env, "step_batch")):
        raise TypeError("parallel topology-bank training requires reset_batch and step_batch support")
    # The production environment skips auto-reset construction on ordinary
    # ticks. Small external/test environments may expose only scalar step.
    scalar_or_batched_step = env.step_batch if use_batched_reset and hasattr(env, "step_batch") else jax.vmap(env.step)

    groups = {"primary_envs": num_envs} if frozen else {}

    def step_batch(keys, states, actions, topology_key):
        if topology_bank and hasattr(env, "step_batch"):
            return env.step_batch(keys, states, actions, topology_key, **groups)
        return scalar_or_batched_step(keys, states, actions)

    reset_key, topology_key = jax.random.split(jax.random.PRNGKey(int(base["SEED"])))
    reset_keys = jax.random.split(reset_key, rollout_envs)
    if (topology_bank or population is not None or scripted_red is not None) and hasattr(env, "reset_batch"):
        init_obs, init_env_state = env.reset_batch(reset_keys, topology_key, **groups)
    else:
        init_obs, init_env_state = jax.vmap(env.reset)(reset_keys)
    supplied_params = dict(initial_params or {})

    def init_train_states(rng):
        keys = dict(zip(TEAMS, jax.random.split(rng, len(TEAMS))))
        states = {}
        for team in TEAMS:
            cfg = team_configs[team]
            obs_shape = env.observation_space(agents[team][0]).shape
            params = supplied_params.get(team)
            if params is None:
                params = init_policy_params(networks[team], keys[team], int(obs_shape[-1]))
            state_class = TrainState if population is None and constraint is None else PopulationTrainState
            states[team] = state_class.create(
                apply_fn=networks[team].apply,
                params=params,
                tx=_make_optimizer(cfg),
                **({"ppo_updates": jnp.int32(0)} if population is not None or constraint is not None else {}),
            )
            if frozen:
                # Match the explicit int32 counter restored from the full-state checkpoint.
                states[team] = states[team].replace(step=jnp.int32(0))
        return states

    updaters = {
        team: _make_team_updater(
            networks[team],
            {
                **team_configs[team],
                "MASK_EMPTY_MINIBATCHES": population is not None or constraint is not None,
                **(
                    {
                        "NORMALIZE_ADVANTAGES": False,
                        "GAE_LAMBDA": constraint.attribute_gae_lambda,
                        "REFERENCE_GAE_LAMBDA": constraint.reference_gae_lambda,
                    }
                    if constraint is not None
                    else {}
                ),
            },
        )
        for team in trainable_teams
    }
    reward_info_keys = REWARD_METRICS + ("reward_selected", "red_reward_selected", "cia_valid")
    info_keys = reward_info_keys + GAME_COUNTERS
    if population is not None:
        info_keys += tuple(f"learned_red.{key}" for key in reward_info_keys)
        info_keys += tuple(
            f"population.{name}.{key}" for name in OPPONENT_NAMES for key in ("steps", "episodes", "return")
        )
    recurrent = {team: is_recurrent(networks[team]) for team in TEAMS}
    centralized = {team: has_centralized_critic(networks[team]) and team in trainable_teams for team in TEAMS}

    def critic_observations(team, env_state):
        if not centralized[team]:
            return None
        return jax.vmap(lambda s: env.get_critic_obs(s, networks[team].critic_input, team=team))(env_state)

    # One sequence per (env, agent), ordered env-major to match the flatten in
    # the rollout and the reshape in the updater.
    sequence_counts = {team: rollout_envs * num_agents[team] for team in TEAMS}

    def training_carry(team, carry):
        if rollout_envs == num_envs or carry is None:
            return carry
        part = team_slices[team]
        return jax.tree.map(
            lambda x: x.reshape((rollout_envs, num_agents[team], -1))[part].reshape((num_envs * num_agents[team], -1)),
            carry,
        )

    def initial_alignment_state():
        if constraint is None:
            return None
        return {
            "constraint": initial_constraint_state(constraint, num_envs),
            "carries": {team: initial_carry(networks[team], sequence_counts[team]) for team in TEAMS},
            "resets": {team: jnp.ones((num_envs, num_agents[team]), jnp.bool_) for team in TEAMS},
            "reference_carries": tuple(initial_carry(net, sequence_counts["red"]) for net in reference_networks),
            "reference_ids": jax.random.choice(
                jax.random.PRNGKey(int(base["SEED"]) + 7129),
                len(references),
                shape=(num_envs,),
                p=reference_weights,
            )
            if learned_reference
            else jnp.zeros(num_envs, jnp.int32),
        }

    # Do not donate the nested team state here. Small scalar leaves in the two
    # reward-normalizer pytrees may alias after construction, and XLA rejects
    # donating one physical buffer through two flattened arguments.
    @jax.jit
    def collect_and_update(
        train_states,
        env_state,
        obs,
        rng,
        reward_norm_states,
        update_idx=None,
        adaptive_state=None,
        alignment_state=None,
    ):
        if (constraint is None) != (alignment_state is None):
            raise ValueError("alignment_state is required exactly when constraint alignment is enabled")
        if update_idx is None and any(update_intervals[team] > 1 for team in trainable_teams):
            raise ValueError("update_idx is required when UPDATE_EVERY is greater than 1")
        if adaptive_settings is not None:
            if adaptive_state is None or update_idx is None:
                raise ValueError("adaptive_state and update_idx are required for ADAPTIVE_UPDATES")
            if adaptive_state.blue_returns.shape != (adaptive_settings.window_blue_updates,):
                raise ValueError("adaptive_state window must match ADAPTIVE_UPDATES.window_blue_updates")
        elif adaptive_state is not None:
            raise ValueError("adaptive_state requires ADAPTIVE_UPDATES")
        rollout_number = 1 if update_idx is None else update_idx + 1
        if frozen:
            if update_idx is None:
                raise ValueError("Frozen Red rotation requires the absolute update")
            assignment_key = jax.random.fold_in(jax.random.PRNGKey(int(base["SEED"]) + 319), update_idx)
            frozen_ids = jax.random.permutation(assignment_key, jnp.arange(half) % len(frozen))
        info_init = {key: jnp.zeros(rollout_envs, dtype=jnp.float32) for key in info_keys}
        # Truncated BPTT with the window set to the rollout. NUM_STEPS is the
        # recipe's episode_length and every env resets on the same tick, so a
        # window boundary is an episode boundary and starting from a blank
        # hidden state loses nothing. Mid-window resets, if a future recipe
        # ever produces them, are still handled by the per-row reset flags.
        window_carries = {team: initial_carry(networks[team], sequence_counts[team]) for team in TEAMS}
        # Row 0 of a window opens a sequence, so it resets by definition.
        reset_init = {team: jnp.ones((rollout_envs, num_agents[team]), dtype=jnp.bool_) for team in TEAMS}

        if constraint is not None:
            window_carries = alignment_state["carries"]
            reset_init = alignment_state["resets"]
        constraint_stats = jnp.zeros(3, jnp.float32)

        def env_step(carry, _):
            env_state, obs, rng, norm_states, info_sums, carries, resets, alignment_state, constraint_stats = carry
            masks = jax.vmap(env.get_avail_actions)(env_state)
            rng, blue_key, red_key, step_key = jax.random.split(rng, 4)
            actions = {}
            transition_parts = {}

            # Both teams consume the same pre-step state before any action is
            # applied.  Keeping these forward passes together is intentional.
            for team, action_key in (("blue", blue_key), ("red", red_key)):
                names = agents[team]
                obs_batch = jnp.stack([obs[name] for name in names], axis=1)
                mask_batch = jnp.stack([masks[name] for name in names], axis=1)
                flat_obs = obs_batch.reshape((-1, obs_batch.shape[-1]))
                flat_mask = mask_batch.reshape((-1, mask_batch.shape[-1]))
                critic_obs = critic_observations(team, env_state)
                if team == "red" and scripted_red is not None:
                    # FSM dispatch ignores these placeholders. Reference slots
                    # get immutable pool actions below; neither uses this net.
                    shape = (rollout_envs, num_agents[team])
                    team_actions = jnp.zeros(shape, jnp.int32)
                    for name in names:
                        actions[name] = jnp.zeros(rollout_envs, jnp.int32)
                    transition_parts[team] = (
                        obs_batch,
                        mask_batch,
                        team_actions,
                        jnp.zeros(shape),
                        jnp.zeros(shape),
                        None,
                    )
                    continue
                pi, value, carries[team] = policy_step(
                    networks[team],
                    train_states[team].params,
                    flat_obs,
                    flat_mask,
                    carry=carries[team],
                    reset=resets[team].reshape(-1),
                    critic_obs=None if critic_obs is None else critic_obs.reshape((-1, critic_obs.shape[-1])),
                )
                if constraint is not None and team == "blue":
                    heads = jnp.repeat(reference_mask.astype(jnp.int32), num_agents[team])
                    value = jnp.take_along_axis(value, heads[:, None], axis=-1)[:, 0]
                flat_action = pi.sample(seed=action_key)
                flat_log_prob = pi.log_prob(flat_action)
                shape = (rollout_envs, num_agents[team])
                team_actions = flat_action.reshape(shape)
                for idx, name in enumerate(names):
                    actions[name] = team_actions[:, idx]
                transition_parts[team] = (
                    obs_batch,
                    mask_batch,
                    team_actions,
                    value.reshape(shape),
                    flat_log_prob.reshape(shape),
                    critic_obs,
                )

            if frozen:
                red_obs, red_masks = transition_parts["red"][:2]
                batch = slice(half, num_envs)
                frozen_obs = red_obs[batch].reshape((-1, red_obs.shape[-1]))
                frozen_masks = red_masks[batch].reshape((-1, red_masks.shape[-1]))
                frozen_key = jax.random.fold_in(red_key, 1)
                # Identical random draws across pool sizes keep action sampling
                # paired for slots that receive the same immutable network.
                for index, weights in enumerate(frozen):
                    dist, _, _ = policy_step(networks["red"], weights, frozen_obs, frozen_masks)
                    sampled = dist.sample(seed=frozen_key).reshape((half, num_agents["red"]))
                    for j, name in enumerate(agents["red"]):
                        current = actions[name][batch]
                        actions[name] = (
                            actions[name].at[batch].set(jnp.where(frozen_ids == index, sampled[:, j], current))
                        )

            if learned_reference:
                ref_obs = jnp.stack([obs[name] for name in agents["red"]], axis=1)
                ref_mask = jnp.stack([masks[name] for name in agents["red"]], axis=1)
                next_reference_carries = []
                for index, (net, entry, ref_carry) in enumerate(
                    zip(reference_networks, references, alignment_state["reference_carries"], strict=True)
                ):
                    rng, ref_key = jax.random.split(rng)
                    pi, _, ref_carry = policy_step(
                        net,
                        entry.weights,
                        ref_obs.reshape((-1, ref_obs.shape[-1])),
                        ref_mask.reshape((-1, ref_mask.shape[-1])),
                        carry=ref_carry,
                        reset=resets["red"].reshape(-1),
                    )
                    ref_actions = pi.sample(seed=ref_key).reshape((num_envs, num_agents["red"]))
                    selected = reference_mask & (alignment_state["reference_ids"] == index)
                    for agent_index, name in enumerate(agents["red"]):
                        actions[name] = jnp.where(selected, ref_actions[:, agent_index], actions[name])
                    next_reference_carries.append(ref_carry)
                alignment_state = {**alignment_state, "reference_carries": tuple(next_reference_carries)}

            before = env_state.state
            step_key, topology_key = jax.random.split(step_key)
            step_keys = jax.random.split(step_key, rollout_envs)
            new_obs, new_env_state, rewards, dones, infos = step_batch(step_keys, env_state, actions, topology_key)
            if population is not None:
                learned = env_state.opponent_id == 0
                # Mask before accumulating: undefined CIA diagnostics from a
                # scripted game must not contaminate learned Red's metrics.
                infos.update({f"learned_red.{key}": jnp.where(learned, infos[key], 0) for key in reward_info_keys})
                for opponent_id, name in enumerate(OPPONENT_NAMES):
                    selected = env_state.opponent_id == opponent_id
                    infos[f"population.{name}.steps"] = selected.astype(jnp.float32)
                    infos[f"population.{name}.episodes"] = selected & (before.time == 0)
                    infos[f"population.{name}.return"] = jnp.where(selected, infos["reward_selected"], 0)
            info_sums = {key: info_sums[key] + jnp.asarray(infos[key], dtype=jnp.float32) for key in info_keys}
            done_env = dones["__all__"].astype(jnp.float32)
            if constraint is not None:
                accounting, step_stats = constraint_step(
                    alignment_state["constraint"],
                    infos["reward_default"],
                    done_env > 0,
                    reference_mask,
                    floor,
                    num_steps,
                )
                constraint_stats += step_stats
                rng, ref_select_key = jax.random.split(rng)
                next_ids = (
                    jax.random.choice(ref_select_key, len(references), shape=(num_envs,), p=reference_weights)
                    if learned_reference
                    else alignment_state["reference_ids"]
                )
                alignment_state = {
                    **alignment_state,
                    "constraint": accounting,
                    "reference_ids": jnp.where(done_env > 0, next_ids, alignment_state["reference_ids"]),
                }
            transitions = {}
            next_resets = {}
            for team in TEAMS:
                names = agents[team]
                obs_batch, mask_batch, team_actions, value, log_prob, critic_obs = transition_parts[team]
                part = team_slices[team]
                sample_mask = (env_state.opponent_id[part] == 0) if population is not None and team == "red" else None
                raw_reward = rewards[names[0]][part]
                if constraint is not None:
                    target = infos[f"reward_cia_{constraint.target.lower()}"] / num_steps
                    raw_reward = (
                        jnp.where(reference_mask, infos["reward_default"] / num_steps, target)
                        if team == "blue"
                        else -target
                    )
                    if team == "red":
                        sample_mask = ~reference_mask
                scaled_reward, next_norm = _normalize_reward(
                    raw_reward,
                    done_env[part],
                    norm_states[team],
                    team_configs[team],
                    sample_mask=sample_mask,
                )
                norm_states[team] = next_norm
                reward_batch = jnp.repeat(scaled_reward[:, None], num_agents[team], axis=1)
                episode_done = jnp.repeat(done_env[:, None], num_agents[team], axis=1)
                if team == "blue":
                    idle_before = before.blue_pending_ticks == 0
                    actor_mask = idle_before.astype(jnp.float32)
                    critic_mask = jnp.ones_like(actor_mask)
                    transition_done = episode_done
                    next_resets[team] = next_sequence_reset(team, episode_done, None)
                else:
                    active_before = before.red_agent_active
                    idle_before = before.red_pending_ticks == 0
                    actor_mask = (active_before & idle_before).astype(jnp.float32)
                    # Dormancy is a gap, not a terminal state: an evicted Red
                    # agent is revived by session reassignment later in the same
                    # episode. `critic_mask` keeps those rows out of the losses;
                    # `done` stays real termination so compute_gae can bootstrap
                    # across the gap instead of zeroing Red's future.
                    critic_mask = active_before.astype(jnp.float32)
                    transition_done = episode_done
                    next_resets[team] = next_sequence_reset(team, episode_done, active_before)
                    if population is not None:
                        actor_mask *= learned[:, None]
                        critic_mask *= learned[:, None]
                if constraint is not None and team == "red":
                    actor_mask *= (~reference_mask)[:, None]
                    critic_mask *= (~reference_mask)[:, None]
                transitions[team] = TeamTransition(
                    done=transition_done[part],
                    action=team_actions[part],
                    value=value[part],
                    reward=reward_batch,
                    log_prob=log_prob[part],
                    obs=obs_batch[part],
                    avail_actions=mask_batch[part],
                    actor_mask=actor_mask[part],
                    critic_mask=critic_mask[part],
                    reset=resets[team][part] if recurrent[team] else None,
                    critic_obs=None if critic_obs is None else critic_obs[part],
                    sample_mask=jnp.broadcast_to(sample_mask[:, None], reward_batch.shape)
                    if sample_mask is not None
                    else None,
                    value_head=jnp.broadcast_to(reference_mask[:, None], reward_batch.shape).astype(jnp.int32)
                    if constraint is not None and team == "blue"
                    else None,
                    policy_weight=jnp.broadcast_to(
                        jnp.where(reference_mask, alignment_state["constraint"].multiplier, 1)[:, None],
                        reward_batch.shape,
                    )
                    if constraint is not None and team == "blue"
                    else None,
                )
            return (
                new_env_state,
                new_obs,
                rng,
                norm_states,
                info_sums,
                carries,
                next_resets,
                alignment_state,
                constraint_stats,
            ), transitions

        (
            (env_state, obs, rng, reward_norm_states, info_sums, carries, resets, alignment_state, constraint_stats),
            trajectories,
        ) = jax.lax.scan(
            env_step,
            (
                env_state,
                obs,
                rng,
                reward_norm_states,
                info_init,
                window_carries,
                reset_init,
                alignment_state,
                constraint_stats,
            ),
            None,
            num_steps,
        )

        # Gate Red updates on Blue's selected objective before normalization,
        # including CIA shaping when enabled.
        raw_blue_return = info_sums["reward_selected"][:num_envs].mean()
        red_available = (
            jnp.any(trajectories["red"].critic_mask > 0)
            if population is not None or constraint is not None
            else jnp.asarray(True)
        )
        if adaptive_settings is not None:
            red_update_due, adaptive_state, adaptive_metrics = adaptive_red_update(
                adaptive_settings,
                adaptive_state,
                blue_return=raw_blue_return,
                rollout_number=rollout_number,
                warmup_update_every=update_intervals["red"],
                update_available=red_available,
            )

        metrics = {}
        for team in TEAMS:
            names = agents[team]
            obs_batch = jnp.stack([obs[name] for name in names], axis=1)
            flat_obs = obs_batch.reshape((-1, obs_batch.shape[-1]))
            critic_obs = critic_observations(team, env_state)
            if team == "red" and scripted_red is not None:
                last_value = jnp.zeros(flat_obs.shape[0])
            else:
                _, last_value, _ = policy_step(
                    networks[team],
                    train_states[team].params,
                    flat_obs,
                    carry=carries[team],
                    reset=resets[team].reshape(-1),
                    critic_obs=None if critic_obs is None else critic_obs.reshape((-1, critic_obs.shape[-1])),
                )
            if constraint is not None and team == "blue":
                heads = jnp.repeat(reference_mask.astype(jnp.int32), num_agents[team])
                last_value = jnp.take_along_axis(last_value, heads[:, None], axis=-1)[:, 0]
            last_value = last_value.reshape((rollout_envs, num_agents[team]))
            if team == "red":
                last_value = last_value * env_state.state.red_agent_active.astype(jnp.float32)
                if population is not None:
                    last_value *= (env_state.opponent_id == 0)[:, None]
                if constraint is not None:
                    last_value *= (~reference_mask)[:, None]
            last_value = last_value[team_slices[team]]

            zero = jnp.zeros((), dtype=jnp.float32)
            empty_metrics = {
                "total_loss": zero,
                "actor_loss": zero,
                "critic_loss": zero,
                "entropy": zero,
                "approx_kl": zero,
                "clip_frac": zero,
                "explained_var": zero,
                "pre_clip_grad_norm": zero,
                "grad_norm": zero,
            }
            did_update = jnp.asarray(False)
            team_metrics = empty_metrics
            if team in trainable_teams:
                rng, update_key = jax.random.split(rng)

                def update_team(state):
                    state, _, result = updaters[team](
                        state,
                        trajectories[team],
                        last_value,
                        update_key,
                        init_carry=training_carry(team, window_carries[team]),
                    )
                    return state, result

                adaptive_red = team == "red" and adaptive_settings is not None
                did_update = (
                    red_update_due if adaptive_red else jnp.asarray(rollout_number % update_intervals[team] == 0)
                )
                if team == "red":
                    did_update &= red_available
                if update_intervals[team] == 1 and not adaptive_red and population is None and constraint is None:
                    train_states[team], team_metrics = update_team(train_states[team])
                else:
                    train_states[team], team_metrics = jax.lax.cond(
                        did_update,
                        update_team,
                        lambda state: (state, empty_metrics),
                        train_states[team],
                    )
            team_metrics["updated"] = did_update.astype(jnp.float32)
            cfg = team_configs[team]
            team_metrics["update_count"] = (
                train_states[team].ppo_updates
                if population is not None or constraint is not None
                else train_states[team].step // (cfg["NUM_MINIBATCHES"] * cfg["UPDATE_EPOCHS"])
            )
            if team == "red" and adaptive_settings is not None:
                team_metrics.update(adaptive_metrics)
            part = team_slices[team]
            if team == "red" and population is not None:
                sample_mask = trajectories[team].sample_mask
                eligible_steps = sample_mask[:, :, 0].sum()
                rollout_rewards = {
                    key: info_sums[f"learned_red.{key}"][part].sum() * num_steps / jnp.maximum(eligible_steps, 1)
                    for key in reward_info_keys
                }
                cia_valid = info_sums["learned_red.cia_valid"][part].sum() == eligible_steps
            else:
                rollout_rewards = {key: info_sums[key][part].mean() for key in reward_info_keys}
                cia_valid = jnp.all(info_sums["cia_valid"][part] == num_steps)
            sign = 1.0 if team == "blue" else -1.0
            for component in REWARD_METRICS:
                team_metrics[component] = sign * rollout_rewards[component]
            if team == "red" and base["TRAIN_VARIANT"].red_reward == "damage":
                default_red = -(rollout_rewards["reward_ria"] + rollout_rewards["reward_lwf"])
                team_metrics["reward_default"] = default_red
                team_metrics["reward_shaping"] = jnp.where(
                    cia_valid,
                    default_red - rollout_rewards["reward_cia"],
                    jnp.nan,
                )
                team_metrics["reward_asf"] = jnp.float32(0)
                team_metrics["action_cost"] = jnp.float32(0)
            selected_key = "reward_selected" if team == "blue" else "red_reward_selected"
            raw_return = rollout_rewards[selected_key]
            team_metrics["raw_rollout_return"] = raw_return
            team_metrics["mean_rollout_return"] = trajectories[team].reward.sum(axis=0).mean()
            if team == "red" and population is not None:
                team_metrics["mean_rollout_return"] = _masked_mean(trajectories[team].reward, sample_mask) * num_steps
                team_metrics["usable_env_steps"] = eligible_steps
                team_metrics["usable_samples"] = trajectories[team].critic_mask.sum()
                team_metrics["optimizer_steps"] = train_states[team].step
            if constraint is not None:
                learning_return = _masked_mean(
                    info_sums[f"reward_cia_{constraint.target.lower()}"] / num_steps, ~reference_mask
                )
                team_metrics["raw_rollout_return"] = learning_return if team == "blue" else -learning_return
                team_metrics["mean_rollout_return"] = team_metrics["raw_rollout_return"]
            team_metrics["actor_fraction"] = trajectories[team].actor_mask.mean()
            team_metrics["critic_fraction"] = trajectories[team].critic_mask.mean()
            metrics[team] = team_metrics

        metrics["game"] = {
            "blue_return": metrics["blue"]["raw_rollout_return"],
            "red_return": info_sums["red_reward_selected"][:num_envs].mean(),
            # Unsigned game outcomes. Unlike the returns these are not
            # zero-sum, so they show absolute progress for one team without
            # the other team's decline confounding it.
            **{counter: info_sums[counter][:num_envs].mean() for counter in GAME_COUNTERS},
        }
        if population is not None:
            population_metrics = {
                "mixed_blue_return": raw_blue_return,
                "supplemental_env_steps": jnp.int32((rollout_envs - num_envs) * num_steps),
                "simulation_env_steps": jnp.int32(rollout_envs * num_steps),
            }
            for name, percentage in zip(OPPONENT_NAMES, population.percentages, strict=True):
                steps = info_sums[f"population.{name}.steps"][:num_envs].sum()
                population_metrics.update(
                    {
                        f"{name}.configured_percentage": jnp.float32(percentage),
                        f"{name}.observed_percentage": 100 * steps / (num_envs * num_steps),
                        f"{name}.env_steps": steps,
                        f"{name}.episodes": info_sums[f"population.{name}.episodes"][:num_envs].sum(),
                        f"{name}.blue_return": info_sums[f"population.{name}.return"][:num_envs].sum()
                        * num_steps
                        / jnp.maximum(steps, 1),
                    }
                )
            metrics["population"] = population_metrics
        if frozen:
            frozen_returns = info_sums["reward_selected"][half:num_envs]
            stats = {
                "shared_games": jnp.int32(half),
                "supplemental_games": jnp.int32(half),
                "learning_return": info_sums["reward_selected"][:half].mean(),
                "frozen_return": frozen_returns.mean(),
            }
            for index in range(len(frozen)):
                selected = frozen_ids == index
                stats[f"opponent_{index}_games"] = selected.sum()
                stats[f"opponent_{index}_return"] = jnp.where(selected, frozen_returns, 0).sum() / selected.sum()
            metrics["frozen"] = stats
        if constraint is not None:
            accounting, constraint_metrics = update_multiplier(
                alignment_state["constraint"],
                constraint_stats,
                constraint,
                floor,
                num_steps,
            )
            constraint_metrics["multiplier_used"] = alignment_state["constraint"].multiplier
            constraint_metrics["target_score"] = metrics["blue"]["raw_rollout_return"]
            for key in ("c", "i", "a"):
                constraint_metrics[f"learning_{key}"] = _masked_mean(
                    info_sums[f"reward_cia_{key}"] / num_steps, ~reference_mask
                )
                constraint_metrics[f"reference_{key}"] = _masked_mean(
                    info_sums[f"reward_cia_{key}"] / num_steps, reference_mask
                )
            for team in TEAMS:
                constraint_metrics[f"{team}_optimizer_steps"] = train_states[team].step
                constraint_metrics[f"{team}_updates"] = train_states[team].ppo_updates
            constraint_metrics["learning_default_return"] = _masked_mean(info_sums["reward_default"], ~reference_mask)
            metrics["constraint"] = constraint_metrics
            metrics["game"]["red_return"] = metrics["red"]["raw_rollout_return"]
            alignment_state = {**alignment_state, "constraint": accounting, "carries": carries, "resets": resets}
        result = (train_states, env_state, obs, rng, reward_norm_states, metrics)
        if constraint is not None:
            return (*result, alignment_state)
        return (*result, adaptive_state) if adaptive_settings is not None else result

    collect_and_update.initial_alignment_state = initial_alignment_state
    return env, init_obs, init_env_state, init_train_states, collect_and_update


__all__ = [
    "GAME_COUNTERS",
    "REWARD_COMPONENTS",
    "RewardNormState",
    "TeamTransition",
    "compute_gae",
    "initial_reward_norm_state",
    "make_joint_train",
    "next_sequence_reset",
]
