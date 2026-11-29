"""Record the matched hierarchical Blue training and held-out CPU evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from policy import BlueActorCritic, blue_mask, recovery_actions

from jaxborg.actions.encoding import BLUE_ALLOW_TRAFFIC_END, BLUE_SLEEP
from jaxborg.checkpoint import load_jax_params, save_jax_params
from jaxborg.evaluation.capture_store import (
    add_artifact,
    finish_evaluation,
    finish_training,
    record_episode,
    record_training_update,
    start_evaluation,
    start_training,
)
from jaxborg.evaluation.jax_env_factory import make_jax_env
from jaxborg.evaluation.provenance import collect_provenance
from jaxborg.recipe import load, project_jax
from scripts.train.algorithms.ippo_jax import RewardNormState, make_train

HERE = Path(__file__).resolve().parent
TRAINER = HERE.parents[1] / "scripts/train/algorithms"
PROTOCOL_PATH = HERE / "protocol.json"
RECIPE_PATH = HERE / "recipe.yaml"
PROTOCOL = json.loads(PROTOCOL_PATH.read_text())
DESIGN = PROTOCOL["extensions"]["blue_hierarchy"]["values"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def provenance(args):
    facts = collect_provenance(expected_revision=args.revision, entrypoint=Path(__file__), source_roots=(HERE, TRAINER))
    resolved = {
        **facts.configuration,
        "condition": args.condition,
        "training_seed": args.seed,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "backend": jax.default_backend(),
        "device": jax.local_devices()[0].device_kind,
    }
    return facts, resolved


def tracked(capture):
    if capture.tracking is None:
        raise RuntimeError("The dedicated tracking service could not record this attempt")
    run_id = capture.tracking.run_id
    if not capture.tracking.client.get_run(run_id).info.artifact_uri.startswith("mlflow-artifacts:/"):
        raise RuntimeError("Expected shared-service MLflow artifacts")
    return run_id


def checkpoint(temporary, capture, params, stage):
    path = temporary / f"{stage}.safetensors"
    save_jax_params(path, params, action_dim=BLUE_ALLOW_TRAFFIC_END)
    add_artifact(capture, path, role=f"{stage} Blue checkpoint")
    return path


def verify_joint_policy(network, params, observations):
    inputs = jnp.stack([observations[agent][0] for agent in observations])
    allow = jnp.ones((inputs.shape[0], BLUE_ALLOW_TRAFFIC_END), dtype=bool)
    recovery = recovery_actions()
    full, _ = network.apply(params, inputs, allow)
    group = np.asarray(jax.nn.softmax(full.logits)[..., recovery].sum(-1))
    if not ((group > 0) & (group < 1)).all():
        raise ValueError("The learned router must initially support both legal skills")
    forced_wait = allow & (jnp.arange(allow.shape[-1]) == BLUE_SLEEP)
    wait, _ = network.apply(params, inputs, forced_wait)
    np.testing.assert_array_equal(jnp.argmax(wait.logits, axis=-1), BLUE_SLEEP)
    np.testing.assert_allclose(wait.entropy(), 0.0)


def verify_updates(initial, final):
    before, after = initial["params"], final["params"]
    delta = np.asarray(after["primitive"]["kernel"]) - np.asarray(before["primitive"]["kernel"])
    recovery = np.asarray(recovery_actions())
    if not (np.any(delta[:, recovery] != 0) and np.any(delta[:, ~recovery] != 0)):
        raise ValueError("Both skill parameter subsets must change")
    if np.array_equal(before["router"]["kernel"], after["router"]["kernel"]):
        raise ValueError("The router parameters did not change")


def train(args, recipe, config):
    expected = "cpu" if args.smoke else "gpu"
    if jax.default_backend() != expected or len(jax.local_devices()) != 1:
        raise ValueError(f"Training stage requires exactly one {expected} device")
    condition = "learned_router" if args.smoke else args.condition
    trial = "smoke-42" if args.smoke else f"{condition}-{args.seed}"
    if args.smoke:
        smoke = DESIGN["smoke"]
        config.update(
            NUM_ENVS=smoke["training_envs"],
            NUM_STEPS=smoke["rollout_steps"],
            NUM_MINIBATCHES=4,
            TOTAL_TIMESTEPS=smoke["training_envs"] * smoke["rollout_steps"] * smoke["updates"],
        )
    config.update(SEED=args.seed, TRAINING_MODE=False)
    facts, resolved = provenance(args)
    steps_per_update = config["NUM_STEPS"] * config["NUM_ENVS"]
    updates = config["TOTAL_TIMESTEPS"] // steps_per_update
    resolved.update(
        recipe=recipe,
        variant=asdict(config["TRAIN_VARIANT"]),
        config={key: value for key, value in config.items() if key not in {"TRAIN_VARIANT", "EVAL_VARIANT"}},
    )
    capture = start_training(
        args.output / "evidence",
        protocol=PROTOCOL,
        trial_id=trial,
        requested_steps=config["TOTAL_TIMESTEPS"],
        requested_updates=updates,
        resolved_config=resolved,
        facts=facts.facts,
        source_files=facts.source_files,
        inputs={"recipe": RECIPE_PATH, "launcher": HERE / "run_itm.sh"},
        track=True,
    )
    try:
        run_id = tracked(capture)
        network = BlueActorCritic(condition, config["HIDDEN_DIM"])
        _, obs, env_state, initialize, update = make_train(config, network, action_mask=blue_mask)
        rng, initial_key = jax.random.split(jax.random.PRNGKey(args.seed + 1))
        learner = initialize(initial_key)
        if args.smoke:
            verify_joint_policy(network, learner.params, obs)
            initial = jax.device_get(learner.params)
        normalization = RewardNormState(
            returns=jnp.zeros(config["NUM_ENVS"]), mean=jnp.float32(0), var=jnp.float32(1), count=jnp.float32(1e-4)
        )
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            checkpoint(directory, capture, learner.params, "initial")
            started = time.perf_counter()
            for index in range(1, updates + 1):
                step_start = time.perf_counter()
                learner, env_state, obs, rng, normalization, metrics = update(
                    learner, env_state, obs, rng, normalization
                )
                metrics = {name: float(value) for name, value in jax.device_get(metrics).items()}
                if not np.isfinite(list(metrics.values())).all():
                    raise ValueError("Nonfinite PPO metric")
                row = {
                    **metrics,
                    "update_idx": index,
                    "env_steps": index * steps_per_update,
                    "team.blue.update_count": index,
                    "team.red.update_count": 0,
                    "update_seconds": time.perf_counter() - step_start,
                }
                record_training_update(capture, row)
                capture.tracking.log_metrics(metrics, step=row["env_steps"])
                print(f"{trial} update {index}/{updates} return {metrics['raw_rollout_return']:.1f}", flush=True)
            elapsed = time.perf_counter() - started
            if args.smoke:
                verify_updates(initial, jax.device_get(learner.params))
            final = checkpoint(directory, capture, learner.params, "final")
            output = args.output / "final.safetensors"
            with final.open("rb") as source, output.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            facts.verify_sources()
            finish_training(capture, status="succeeded")
            save_json(
                args.output / "training.json",
                {
                    "condition": condition,
                    "seed": args.seed,
                    "revision": args.revision,
                    "run_id": run_id,
                    "steps": updates * steps_per_update,
                    "updates": updates,
                    "elapsed_seconds": elapsed,
                    "checkpoint_sha256": digest(output),
                    "attempt_id": capture.attempt_id,
                },
            )
    except BaseException as error:
        if not (capture.directory / "terminal.json").exists():
            finish_training(capture, status="failed", error=error)
        raise


def evaluation_rollout(network, env, steps):
    ids = jnp.arange(env.num_agents)
    masks = jax.vmap(blue_mask, in_axes=(None, 0, None))
    recovery = recovery_actions()

    def one_episode(params, seed, policy_seed):
        observation, state = env.reset(jax.random.PRNGKey(seed))
        dynamics = jax.random.fold_in(jax.random.PRNGKey(seed), 1)
        action_key = jax.random.PRNGKey(policy_seed)

        def step(carry, tick):
            observations, current = carry
            flat = jnp.stack([observations[agent] for agent in env.agents])
            available = masks(current.const, ids, current.state)
            policy, _ = network.apply(params, flat, available)
            actions = policy.sample(jax.random.fold_in(action_key, tick))
            commands = {agent: actions[i] for i, agent in enumerate(env.agents)}
            idle = current.state.blue_pending_ticks == 0
            observations, current, team, dones, _ = env.step_env(jax.random.fold_in(dynamics, tick), current, commands)
            valid = jnp.take_along_axis(available, actions[:, None], axis=-1).all()
            return (observations, current), (
                team[env.agents[0]],
                (recovery[actions] & idle).sum(),
                idle.sum(),
                dones["__all__"],
                valid,
            )

        _, (rewards, recoveries, decisions, dones, legal) = jax.lax.scan(step, (observation, state), jnp.arange(steps))
        return rewards.sum(), recoveries.sum(), decisions.sum(), jnp.all(~dones[:-1]) & dones[-1] & legal.all()

    return jax.jit(jax.vmap(one_episode, in_axes=(None, 0, 0)))


def evaluate(args, config):
    if jax.default_backend() != "cpu":
        raise ValueError("Held-out evaluation runs on CPU")
    source = args.model_dir
    model = source / "final.safetensors"
    trained = json.loads((source / "training.json").read_text())
    if (
        trained["seed"] != args.seed
        or trained["condition"] != args.condition
        or trained["steps"] != DESIGN["environment_steps_per_policy"]
        or trained["checkpoint_sha256"] != digest(model)
    ):
        raise ValueError("Final training checkpoint does not match the declared condition and seed")
    facts, resolved = provenance(args)
    seeds = DESIGN["evaluation_seeds"]
    policy_seeds = [seed + DESIGN["evaluation_policy_seed_offset"] for seed in seeds]
    steps = DESIGN["rollout_steps"]
    resolved.update(training=trained, variant=asdict(config["EVAL_VARIANT"]), evaluation_seeds=seeds)
    capture = start_evaluation(
        args.output / "evidence",
        protocol=PROTOCOL,
        trial_id=f"{args.condition}-{args.seed}",
        requested_episodes=len(seeds),
        resolved_config=resolved,
        facts=facts.facts,
        source_files=facts.source_files,
        inputs={"Blue checkpoint": model, "training identity": source / "training.json"},
        track=True,
    )
    try:
        run_id = tracked(capture)
        params, dimension = load_jax_params(model)
        if dimension != BLUE_ALLOW_TRAFFIC_END:
            raise ValueError("Unexpected Blue action dimension")
        network = BlueActorCritic(args.condition, config["HIDDEN_DIM"])
        env = make_jax_env(config["EVAL_VARIANT"], training_mode=False)
        run = evaluation_rollout(network, env, steps)
        values = jax.device_get(run(params, jnp.asarray(seeds), jnp.asarray(policy_seeds)))
        rewards, recovery, idle, valid = values
        if not valid.all() or not np.isfinite(rewards).all():
            raise ValueError("Illegal action, incorrect horizon, or nonfinite held-out reward")
        episodes = []
        for i, seed in enumerate(seeds):
            record_episode(
                capture, episode_index=i, seed=seed, policy_seed=policy_seeds[i], reward=float(rewards[i]), steps=steps
            )
            episodes.append(
                {
                    "seed": seed,
                    "policy_seed": policy_seeds[i],
                    "return": float(rewards[i]),
                    "recovery_decisions": int(recovery[i]),
                    "idle_decisions": int(idle[i]),
                }
            )
        summary = {
            "condition": args.condition,
            "seed": args.seed,
            "revision": args.revision,
            "checkpoint_sha256": digest(model),
            "run_id": run_id,
            "episodes": episodes,
        }
        with tempfile.TemporaryDirectory() as directory:
            report = Path(directory) / "evaluation.json"
            save_json(report, summary)
            add_artifact(capture, report, role="held-out Blue returns and skill decisions")
        facts.verify_sources()
        finish_evaluation(capture, status="succeeded")
        save_json(args.output / "evaluation.json", summary)
    except BaseException as error:
        if not (capture.directory / "terminal.json").exists():
            finish_evaluation(capture, status="failed", error=error)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--condition", choices=DESIGN["conditions"], required=True)
    parser.add_argument("--seed", type=int, choices=DESIGN["training_seeds"], required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    recipe = load(str(RECIPE_PATH))
    config = project_jax(recipe)
    if args.phase == "train":
        train(args, recipe, config)
    else:
        evaluate(args, config)


if __name__ == "__main__":
    main()
