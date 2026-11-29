"""Time matched stock Blue PPO updates on one or more JAX devices."""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAINER = ROOT / "scripts/train/algorithms"
RECIPE = HERE / "recipe.yaml"
PROTOCOL = HERE / "protocol.json"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from jaxborg.actions.encoding import BLUE_ALLOW_TRAFFIC_END
from jaxborg.checkpoint import save_jax_params
from jaxborg.evaluation.capture_store import add_artifact, finish_training, record_training_update, start_training
from jaxborg.evaluation.provenance import collect_provenance
from jaxborg.policies import make_jax_policy
from jaxborg.recipe import load as load_recipe
from jaxborg.recipe import project_jax
from jaxborg.scenarios.cc4.game_variants import CC4_STOCK
from scripts.train.algorithms.ippo_jax import RewardNormState, make_train

ARMS = {"legacy-1": 1, "mesh-1": 1, "mesh-2": 2, "mesh-4": 4}
SEED = 42
UPDATES = 6


def settings(*, smoke=False):
    recipe = load_recipe(str(RECIPE))
    config = project_jax(recipe)
    config["SEED"] = SEED
    if config["TRAIN_VARIANT"] != CC4_STOCK:
        raise ValueError("Only the unmodified stock environment is a declared condition")
    if smoke:
        config.update(NUM_ENVS=4, NUM_STEPS=2, NUM_MINIBATCHES=2, UPDATE_EPOCHS=1)
        config["TOTAL_TIMESTEPS"] = config["NUM_ENVS"] * config["NUM_STEPS"]
    elif config["TOTAL_TIMESTEPS"] != UPDATES * config["NUM_ENVS"] * config["NUM_STEPS"]:
        raise ValueError("Recipe transition budget must cover exactly the declared updates")
    return recipe, config


def initialize(config, device):
    with jax.default_device(device):
        network = make_jax_policy(
            config["NETWORK_TYPE"],
            action_dim=BLUE_ALLOW_TRAFFIC_END,
            hidden_dim=config["HIDDEN_DIM"],
            hidden_layers=config["HIDDEN_LAYERS"],
            activation=config["ACTIVATION"],
        )
        _, obs, env_state, init_train_state, update = make_train(config, network)
        rng, parameter_key = jax.random.split(jax.random.PRNGKey(config["SEED"] + 1))
        norm = RewardNormState(
            jnp.zeros(config["NUM_ENVS"], dtype=jnp.float32),
            jnp.zeros((), dtype=jnp.float32),
            jnp.ones((), dtype=jnp.float32),
            jnp.asarray(1e-4, dtype=jnp.float32),
        )
        learner = init_train_state(parameter_key)
        learner = learner.replace(step=jnp.asarray(learner.step))
        state = (learner, env_state, obs, rng, norm)
        jax.block_until_ready(state)
    return update, state


def distribute(update, state, devices):
    mesh = Mesh(np.array(devices), ("environment",))
    replicated = NamedSharding(mesh, PartitionSpec())
    environment = NamedSharding(mesh, PartitionSpec("environment"))
    placements = (replicated, environment, environment, replicated, RewardNormState(environment, *[replicated] * 3))
    state = jax.device_put(state, placements)
    update = jax.jit(
        update,
        in_shardings=placements,
        out_shardings=(*placements, replicated),
        donate_argnums=(0, 1, 2, 3, 4),
    )
    return update, state


def make_arm(arm, config, available):
    devices = available[: ARMS[arm]]
    if len(devices) != ARMS[arm]:
        raise ValueError(f"{arm} requires {ARMS[arm]} visible JAX devices")
    update, state = initialize(config.copy(), devices[0])
    if arm != "legacy-1":
        update, state = distribute(update, state, devices)
    return update, state, devices


def verify_placement(state, devices):
    expected = set(devices)
    for leaf in jax.tree.leaves((state[1], state[2], state[4].returns)):
        if leaf.devices() != expected or any(
            shard.data.shape[0] * len(devices) != leaf.shape[0] for shard in leaf.addressable_shards
        ):
            raise ValueError("Environment state is not split evenly across the devices")
    for leaf in jax.tree.leaves((state[0], state[3], state[4].mean, state[4].var, state[4].count)):
        if leaf.devices() != expected or any(shard.data.shape != leaf.shape for shard in leaf.addressable_shards):
            raise ValueError("Model, optimizer, RNG, or reward statistics are not replicated")


def smoke():
    if jax.default_backend() != "cpu" or len(jax.local_devices()) < 2:
        raise ValueError("Smoke check requires at least two CPU JAX devices")
    _, config = settings(smoke=True)
    reference = None
    for arm in ("legacy-1", "mesh-1", "mesh-2"):
        print(f"Running numerical check: {arm}", flush=True)
        update, state, devices = make_arm(arm, config, jax.local_devices())
        result = update(*state)
        verify_placement(result, devices)
        leaves = jax.device_get(jax.tree.leaves(result))
        if reference is None:
            reference = leaves
        else:
            for expected, actual in zip(reference, leaves, strict=True):
                if np.issubdtype(expected.dtype, np.inexact):
                    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5, equal_nan=False)
                else:
                    np.testing.assert_array_equal(actual, expected)
    print("Numerical and device placement checks passed for legacy-1, mesh-1, and mesh-2", flush=True)


def timed_updates(capture, arm, config, devices):
    setup_start = time.perf_counter()
    update, state, used = make_arm(arm, config, devices)
    jax.block_until_ready(state)
    verify_placement(state, used)
    setup_seconds = time.perf_counter() - setup_start
    with TemporaryDirectory() as temporary:
        initial = Path(temporary) / "initial_blue.safetensors"
        save_jax_params(initial, jax.device_get(state[0].params), action_dim=BLUE_ALLOW_TRAFFIC_END)
        add_artifact(capture, initial, role="initial Blue checkpoint")
    compile_start = time.perf_counter()
    executable = update.lower(*state).compile()
    compile_seconds = time.perf_counter() - compile_start
    print(f"{arm} lower/compile: {compile_seconds:.3f} seconds", flush=True)
    step_seconds = []
    steps_per_update = config["NUM_STEPS"] * config["NUM_ENVS"]
    for index in range(1, UPDATES + 1):
        started = time.perf_counter()
        *state, metrics = jax.block_until_ready(executable(*state))
        elapsed = time.perf_counter() - started
        step_seconds.append(elapsed)
        verify_placement(state, used)
        metrics = {name: float(value) for name, value in jax.device_get(metrics).items()}
        if not all(np.isfinite(list(metrics.values()))):
            raise ValueError("PPO update produced a nonfinite metric")
        row = {
            **metrics,
            "update_idx": index,
            "env_steps": index * steps_per_update,
            "team.blue.update_count": index,
            "team.red.update_count": 0,
            "update_seconds": elapsed,
            "throughput_sps": steps_per_update / elapsed,
        }
        record_training_update(capture, row)
        capture.tracking.log_metrics(
            {name: value for name, value in row.items() if name != "update_idx"}, step=row["env_steps"]
        )
        print(f"{arm} update {index}: {row['throughput_sps']:,.0f} transitions/s", flush=True)
    return state[0].params, {
        "arm": arm,
        "setup_seconds": setup_seconds,
        "lower_compile_seconds": compile_seconds,
        "first_update_seconds": step_seconds[0],
        "warm_update_seconds": step_seconds[1:],
        "warm_median_sps": steps_per_update / statistics.median(step_seconds[1:]),
        "gpu_peak_bytes_in_use": [dict(device.memory_stats() or {}).get("peak_bytes_in_use") for device in used],
        "environment_steps_per_update": steps_per_update,
        "active_device_seconds": len(used) * (setup_seconds + compile_seconds + sum(step_seconds)),
    }


def execute(args):
    if jax.default_backend() != "gpu" or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Recorded timing arms require an allocated Slurm GPU")
    if not os.environ.get("MLFLOW_TRACKING_URI") or not os.environ.get("MLFLOW_EXPERIMENT_NAME"):
        raise ValueError("Recorded timing arms require the dedicated tracking service")
    recipe, config = settings()
    devices = jax.local_devices()
    trial = args.trial
    provenance = collect_provenance(
        expected_revision=args.revision, entrypoint=Path(__file__), source_roots=(HERE, TRAINER)
    )
    resolved = {
        **provenance.configuration,
        "recipe": recipe,
        "variant": asdict(config["TRAIN_VARIANT"]),
        "config": {key: value for key, value in config.items() if key not in {"TRAIN_VARIANT", "EVAL_VARIANT"}},
        "trial": trial,
        "devices": [str(device) for device in devices[: ARMS[trial]]],
        "device_kind": devices[0].device_kind,
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
    }
    capture = start_training(
        args.evidence_root,
        protocol=json.loads(PROTOCOL.read_text()),
        trial_id=trial,
        requested_steps=config["TOTAL_TIMESTEPS"],
        requested_updates=UPDATES,
        resolved_config=resolved,
        inputs={"resolved recipe source": RECIPE, "Slurm entrypoint": HERE / "run_itm.sh"},
        source_files=provenance.source_files,
        facts=provenance.facts,
        track=True,
    )
    print(f"Attempt {capture.attempt_id}", flush=True)
    try:
        if capture.tracking is None:
            raise RuntimeError("The dedicated tracking service could not create the execution record")
        artifact_uri = capture.tracking.client.get_run(capture.tracking.run_id).info.artifact_uri
        if not artifact_uri.startswith("mlflow-artifacts:/"):
            raise RuntimeError(f"Scaling run does not use the shared service artifact location: {artifact_uri}")
        params, summary = timed_updates(capture, trial, config, devices)
        capture.tracking.log_metrics({"warm_median_sps": summary["warm_median_sps"]}, step=config["TOTAL_TIMESTEPS"])
        summary["attempt_id"] = capture.attempt_id
        summary["mlflow_run_id"] = capture.tracking.run_id
        with TemporaryDirectory() as temporary:
            result = Path(temporary) / "timing.json"
            result.write_text(json.dumps(summary, indent=2) + "\n")
            add_artifact(capture, result, role="device timing summary")
            model = Path(temporary) / "model_blue.safetensors"
            save_jax_params(model, jax.device_get(params), action_dim=BLUE_ALLOW_TRAFFIC_END)
            add_artifact(capture, model, role="final Blue checkpoint")
        provenance.verify_sources()
    except BaseException as error:
        status = "cancelled" if isinstance(error, KeyboardInterrupt) else "failed"
        finish_training(capture, status=status, error=error)
        raise
    finish_training(capture, status="succeeded")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("smoke")
    run = subparsers.add_parser("run")
    run.add_argument("--trial", required=True, choices=tuple(ARMS))
    run.add_argument("--revision", required=True)
    run.add_argument("--evidence-root", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "smoke":
        smoke()
    else:
        execute(args)


if __name__ == "__main__":
    main()
