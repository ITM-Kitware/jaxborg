"""Run one recorded Blue-only trial with a fixed set of benchmark scripts."""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import mlflow
import numpy as np
from jaxborg.blue_observation_contract import recipe_blue_obs_size
from jaxborg.evaluation.jax_scripted_red import _scripted_variant
from jaxborg.evaluation.resume_state import load_training_state, save_training_state
from pilot import digest, read_plan, verify_checkout, verify_topologies

from jaxborg.actions.encoding import BLUE_ALLOW_TRAFFIC_END
from jaxborg.checkpoint import PolicyBundleEntry, save_jax_bundle, write_sidecar
from jaxborg.evaluation.jax_env_factory import make_jax_env
from jaxborg.mlflow_setup import start_run
from jaxborg.parity.fsm_red_env import FsmRedCC4Env
from jaxborg.recipe import load as load_recipe
from jaxborg.recipe import project_jax, training_teams
from jaxborg.scenarios.cc4.red_selectors import make_red_selector
from scripts.train.algorithms.ippo_jax import RewardNormState, _network_from_arch, make_train


class ScriptedPoolEnv(FsmRedCC4Env):
    """Dispatch among the existing benchmark scripts using the episode's selection."""

    def __init__(self, *, variants, extras_factory, **kwargs):
        self.selectors = tuple(make_red_selector(v.red_agent, target_weight=v.target_weight) for v in variants)

        def pool_extras(key, const):
            return {**extras_factory(key, const), "opponent_id": jnp.int32(0)}

        super().__init__(extras_factory=pool_extras, **kwargs)

    def _select_red_actions(self, env_state, state, roles, keys):
        operands = (state, env_state.const, roles, keys)
        if len(self.selectors) == 1:
            return self.selectors[0](*operands)
        return jax.lax.switch(env_state.extras["opponent_id"], self.selectors, *operands)


def pool_environment(opponents, variant, **settings):
    variants = tuple(_scripted_variant(variant, name) for name in opponents)
    return make_jax_env(variants[0], env_factory=partial(ScriptedPoolEnv, variants=variants), **settings)


def schedule_episode_batch(state, seed, update, count, num_envs):
    inner = state.env_state
    if bool(jax.device_get(jnp.any(inner.state.time != 0))):
        raise ValueError("A rollout must start at the common episode reset boundary")
    balanced_ids = jnp.arange(num_envs, dtype=jnp.int32) % count
    ids = jax.random.permutation(jax.random.fold_in(jax.random.PRNGKey(seed), update), balanced_ids)
    return state.replace(env_state=inner.replace(extras={**inner.extras, "opponent_id": ids}))


def train(root, task, stop_update, resume_update, smoke, smoke_reference):
    plan = read_plan(root)
    verify_checkout(plan)
    trial = plan["trials"][task]
    trial_id = trial["id"]
    verify_topologies(root, plan, trial["maps"])
    recipe_path = root / "inputs" / f"{trial_id}.yaml"
    if digest(recipe_path) != trial["recipe_sha256"]:
        raise ValueError(f"Training recipe hash differs from the manifest: {recipe_path}")
    recipe = load_recipe(str(recipe_path))
    if training_teams(recipe) != ("blue",):
        raise ValueError("The pilot requires a Blue-only recipe")
    config = project_jax(recipe, team="blue")
    config["SEED"] = trial["seed"]
    opponents = trial["opponents"]
    if config["NUM_ENVS"] % len(opponents):
        raise ValueError("The batch must be evenly divisible among the scripts")
    if smoke_reference and resume_update:
        raise ValueError("The smoke reference must start from the beginning")
    scope = "smoke-reference" if smoke_reference else "smoke" if smoke else "training"
    checkpoint_root = root / scope / trial_id
    stage = checkpoint_root / f"update-{stop_update:04d}"
    contract = {"plan_sha256": digest(root / "inputs" / "manifest.json"), "trial": trial_id, "smoke": smoke}
    arch = dict(recipe["arch"])
    action_dim = BLUE_ALLOW_TRAFFIC_END
    network = _network_from_arch(arch, action_dim)
    environment, obs, env_state, initialize, update = make_train(
        config, network, env_factory=partial(pool_environment, opponents)
    )
    env = environment._env
    if env.observation_space(env.agents[0]).shape[-1] != recipe_blue_obs_size(recipe):
        raise ValueError("Blue observation shape differs from the saved recipe")
    if not 0 <= resume_update < stop_update <= config["NUM_UPDATES"]:
        raise ValueError("Expected 0 <= resume update < stop update <= full training budget")
    rng, init_rng = jax.random.split(jax.random.PRNGKey(config["SEED"] + 1))
    train_state = initialize(init_rng)
    norm = RewardNormState(
        returns=jnp.zeros(config["NUM_ENVS"], dtype=jnp.float32),
        mean=jnp.float32(0),
        var=jnp.float32(0),
        count=jnp.float32(1e-4),
    )
    if resume_update:
        previous = checkpoint_root / f"update-{resume_update:04d}"
        record = json.loads((previous / "complete.json").read_text())
        state, _ = load_training_state(
            previous / "training-state.npz",
            template=dict(train=train_state, env=env_state, obs=obs, rng=rng, norm=norm),
            expected_metadata={"contract": contract, "update": resume_update},
            expected_sha256=record["archive_sha256"],
        )
        train_state, env_state, obs, rng, norm = (state[key] for key in ("train", "env", "obs", "rng", "norm"))
    stage.mkdir(parents=True)
    print(f"{trial_id}: updates {resume_update + 1}-{stop_update} of {config['NUM_UPDATES']}", flush=True)
    print(f"JAX devices: {jax.devices()}", flush=True)
    if not smoke:
        run = start_run(
            recipe, backend="jax", seed=trial["seed"], extra_tags={"trial": trial_id, "stage_update": str(stop_update)}
        )
    start = time.monotonic()
    step_size = config["NUM_STEPS"] * config["NUM_ENVS"]
    try:
        with (stage / "metrics.jsonl").open("x") as metrics:
            for index in range(resume_update, stop_update):
                env_state = schedule_episode_batch(env_state, trial["seed"], index, len(opponents), config["NUM_ENVS"])
                train_state, env_state, obs, rng, norm, info = update(train_state, env_state, obs, rng, norm)
                info = {key: float(value) for key, value in jax.device_get(info).items()}
                if not np.isfinite(tuple(info.values())).all():
                    raise ValueError(f"Nonfinite PPO metrics at update {index + 1}")
                steps = (index + 1) * step_size
                row = {
                    **info,
                    "update": index + 1,
                    "steps": steps,
                    "elapsed_seconds": time.monotonic() - start,
                    "opponent_episodes": dict.fromkeys(opponents, config["NUM_ENVS"] // len(opponents)),
                }
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                if not smoke:
                    mlflow.log_metrics(info, step=steps)
                if index == resume_update or (index + 1) % 20 == 0 or index + 1 == stop_update:
                    print(json.dumps(row), flush=True)
        state = dict(train=train_state, env=env_state, obs=obs, rng=rng, norm=norm)
        checkpoint = save_training_state(
            stage / "training-state.npz", state=state, metadata={"contract": contract, "update": stop_update}
        )
        (stage / "training-state.npz").chmod(0o640)
        model = stage / "blue.safetensors"
        save_jax_bundle(
            model,
            {
                "blue": PolicyBundleEntry(
                    weights=train_state.params,
                    team="blue",
                    obs_dim=recipe_blue_obs_size(recipe),
                    action_dim=action_dim,
                    arch=arch,
                    trainable=True,
                    source={"kind": "fresh", "seed": trial["seed"]},
                )
            },
            provenance={"recipe": recipe["meta"]["name"], "seed": trial["seed"], "total_steps": steps},
        )
        write_sidecar(
            stage / "recipe_blue.yaml",
            recipe,
            seed=trial["seed"],
            total_steps=steps,
            backend="jax",
            train_run_id=None if smoke else run.info.run_id,
            extra={"trainable_teams": ["blue"], "model": model.name},
        )
        record = {
            "trial": trial_id,
            "steps": steps,
            "archive_sha256": checkpoint["sha256"],
            "state_sha256": checkpoint["state_sha256"],
            "model_sha256": digest(model),
        }
        piece = stage / ".complete.json"
        piece.write_text(json.dumps(record, indent=2) + "\n")
        piece.rename(stage / "complete.json")
    finally:
        if not smoke:
            mlflow.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", type=int)
    parser.add_argument("stop_update", type=int)
    parser.add_argument("--resume-update", type=int, default=0)
    smoke_mode = parser.add_mutually_exclusive_group()
    smoke_mode.add_argument("--smoke", action="store_true")
    smoke_mode.add_argument("--smoke-reference", action="store_true")
    args = parser.parse_args()
    train(
        args.root,
        args.task,
        args.stop_update,
        args.resume_update,
        args.smoke or args.smoke_reference,
        args.smoke_reference,
    )
