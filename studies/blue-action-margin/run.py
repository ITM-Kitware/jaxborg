"""Evaluate three selectors on fixed CAGE 4 Blue policies and stock cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml
from jaxborg.evaluation.jax_scripted_red import (
    JaxScriptedRedEpisode,
    _blue_policy_action_masks,
    _fixed_role_state,
    evaluate_jax_scripted_reds,
    score_resilience_state,
)
from jaxborg.evaluation.joint_capture import outside_source, retained_json
from mlflow import MlflowClient

from jaxborg.actions.encoding import decode_blue_action
from jaxborg.evaluation.capture_store import (
    fail_evaluation,
    finish_evaluation,
    json_configuration,
    record_episode,
    start_evaluation,
)
from jaxborg.evaluation.provenance import collect_provenance, topology_evidence
from jaxborg.policies import initial_carry, policy_step
from jaxborg.scenarios.cc4.game_variant import GameVariant

HERE = Path(__file__).resolve().parent
MODES = ("sampled", "argmax", "margin")
REWARD_FIELDS = ("reward_ria", "reward_lwf", "reward_asf", "action_cost")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def intact(item):
    path = Path(item["path"])
    if sha(path) != item["sha256"]:
        raise ValueError(f"Changed declared input: {path}")
    return path


@partial(jax.jit, static_argnames=("module", "mode"))
def select(module, weights, obs, masks, carry, key, mode, threshold):
    distribution, _, carry = policy_step(module, weights, obs, masks, carry=carry)
    probabilities = jax.nn.softmax(distribution.logits, axis=-1)
    top, _ = jax.lax.top_k(probabilities, 2)
    margin = top[:, 0] - top[:, 1]
    greedy = jnp.argmax(distribution.logits, axis=-1)
    low = margin < threshold
    if mode == "argmax":
        actions = greedy
    else:
        sampled = distribution.sample(seed=key)
        actions = sampled if mode == "sampled" else jnp.where(low, sampled, greedy)
    legal = jnp.take_along_axis(masks, actions[:, None], axis=1)[:, 0]
    return actions, carry, margin, low, legal


@jax.jit
def target_hosts(actions, const):
    return jax.vmap(lambda action, agent: decode_blue_action(action, agent, const)[1])(
        actions, jnp.arange(actions.shape[0])
    )


def run_episode(policy, *, env, variant, case, deterministic, mode, threshold, outputs):
    if deterministic != (mode == "argmax"):
        raise ValueError("Selection mode disagrees with the archived evaluator")
    rng, reset_key = jax.random.split(jax.random.PRNGKey(case.episode_seed))
    observations, state = env.reset_at_topology(reset_key, case.topology_index)
    state = _fixed_role_state(state, case)
    agents = tuple(env.agents)
    carry = initial_carry(policy.module, len(agents))
    total = 0.0
    cia = []
    reward_components = dict.fromkeys(REWARD_FIELDS, 0.0)
    last = [None] * len(agents)
    hosts_seen = [set() for _ in agents]
    decisions = repeats = repeat_opportunities = low_count = 0
    margin_sum = 0.0
    for step in range(1, variant.num_steps + 1):
        actions_obs = jnp.stack([observations[agent] for agent in agents])
        masks = _blue_policy_action_masks(env, state, agents)
        rng, policy_key = jax.random.split(rng)
        actions, carry, margins, low, legal = select(
            policy.module, policy.weights, actions_obs, masks, carry, policy_key, mode, threshold
        )
        values = jax.device_get(
            (
                actions,
                target_hosts(actions, state.const),
                margins,
                low,
                legal,
                (state.state.blue_pending_ticks == 0) & (masks.sum(axis=-1) > 1),
            )
        )
        chosen, hosts, margins, low, legal, genuine = values
        if not np.all(legal):
            raise ValueError("Blue selected an illegal action")
        for index in np.flatnonzero(genuine):
            decisions += 1
            low_count += int(low[index])
            margin_sum += float(margins[index])
            if last[index] is not None:
                repeat_opportunities += 1
                repeats += int(last[index] == chosen[index])
            last[index] = int(chosen[index])
            if hosts[index] >= 0:
                hosts_seen[index].add(int(hosts[index]))
        by_agent = {agent: actions[index].astype(jnp.int32) for index, agent in enumerate(agents)}
        rng, step_key = jax.random.split(rng)
        transition_key = jax.random.split(step_key, 3)[0]
        observations, state, rewards, dones, info = env.step_env(transition_key, state, by_agent)
        team_reward, components, step_cia = jax.device_get(
            (
                rewards[agents[0]],
                {name: info[name] for name in REWARD_FIELDS},
                score_resilience_state(state.state, state.extras["host_resilience_role"]),
            )
        )
        total += float(team_reward)
        for name, value in components.items():
            reward_components[name] += float(value)
        cia.append(step_cia)
        if bool(dones["__all__"]):
            break
    if step != variant.num_steps or not bool(dones["__all__"]):
        raise ValueError(f"Episode ended {(step, bool(dones['__all__']))}, expected full horizon")
    if not np.isclose(total, sum(reward_components.values()), rtol=0, atol=1e-5):
        raise ValueError(f"Reward components do not reconcile with native Blue score: {total}, {reward_components}")
    outputs.append(
        {
            "topology_fingerprint": case.topology_fingerprint,
            "seed": case.episode_seed,
            "steps": step,
            "blue_return": total,
            "reward_components": reward_components,
            "genuine_decisions": decisions,
            "low_margin_decisions": low_count,
            "mean_probability_margin": margin_sum / decisions,
            "repeat_count": repeats,
            "repeat_opportunities": repeat_opportunities,
            "unique_target_hosts_by_agent": [len(hosts) for hosts in hosts_seen],
        }
    )
    return JaxScriptedRedEpisode(reward=total, cia=tuple(float(value) for value in np.mean(cia, axis=0)))


def run_trial(root, protocol, manifest, provenance, stage, model, mode):
    started = time.perf_counter()
    trial_id = f"{stage}-{model['id']}-{mode}"
    cases = manifest[stage]
    threshold = json.loads((HERE / "design.json").read_text())["threshold"]
    if threshold != manifest["threshold"]:
        raise ValueError("Prepared threshold differs from the study design")
    variant = GameVariant(name="cc4_stock", cage4_enhanced_obs=True, resilience_roles=True)
    checkpoint = intact(model["model"])
    sidecar = intact(model["sidecar"])
    recipe = intact(model["effective_recipe"])
    choices = [intact(item) for item in cases["topologies"]]
    seeds = cases["seeds"]
    inputs = {
        "blue checkpoint": checkpoint,
        "blue sidecar": sidecar,
        "study design": HERE / "design.json",
        "study lineage": root / "inputs" / "source-lineage.json",
        "effective recipe": recipe,
        "study manifest": root / "inputs" / "manifest.json",
        **{f"topology {i}": path for i, path in enumerate(choices)},
    }
    hashes = {role: sha(path) for role, path in inputs.items()}
    configuration = json_configuration(
        {
            "selection": mode,
            "threshold": threshold,
            "base_variant": variant,
            "eval_env": "jax_fsm",
            "opponent": "stock fsm",
            "checkpoint": model,
            "seeds": seeds,
            "topology": topology_evidence(
                choices, [hashes[f"topology {i}"] for i in range(len(choices))], sampling="exhaustive"
            ),
            "execution": provenance.configuration,
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        }
    )
    capture = start_evaluation(
        outside_source(root / "evidence"),
        protocol=protocol,
        trial_id=trial_id,
        requested_episodes=len(choices) * len(seeds),
        resolved_config=configuration,
        facts=provenance.facts,
        inputs=inputs,
        source_files=provenance.source_files,
        track=True,
    )
    outputs = []
    try:
        provenance.verify_sources()
        for role, expected in hashes.items():
            if sha(capture.inputs[role]) != expected:
                raise ValueError(f"Retained evaluation input changed: {role}")
        rows = evaluate_jax_scripted_reds(
            capture.inputs["blue checkpoint"],
            base_variant=variant,
            topology_paths=[capture.inputs[f"topology {i}"] for i in range(len(choices))],
            reds=["fsm"],
            seeds=seeds,
            episodes_per_seed=1,
            deterministic=mode == "argmax",
            progress=True,
            recipe=yaml.safe_load(capture.inputs["effective recipe"].read_text()),
            episode_runner=partial(run_episode, mode=mode, threshold=threshold, outputs=outputs),
        )
        for i, (seed, fingerprint, reward, output) in enumerate(
            zip(
                rows[0]["per_episode_seeds"],
                rows[0]["per_episode_topology_fingerprints"],
                rows[0]["per_episode"],
                outputs,
                strict=True,
            )
        ):
            if (output["seed"], output["topology_fingerprint"], output["blue_return"]) != (seed, fingerprint, reward):
                raise ValueError("Episode evidence differs from the evaluator ledger")
            record_episode(capture, episode_index=i, seed=seed, reward=reward, steps=output["steps"])
        retained_json(capture, "blue-behavior.json", outputs, "Blue decision and reward evidence")
        provenance.verify_sources()
    except BaseException as error:
        fail_evaluation(capture, error)
        raise
    finish_evaluation(capture, status="succeeded")
    run = MlflowClient().get_run(capture.tracking.run_id)
    if run.info.status != "FINISHED" or run.data.tags.get("jaxborg.tracking.delivery") == "failed":
        raise RuntimeError(f"Tracking delivery did not finish: {run.info.run_id}")
    artifact_path = Path("evidence") / capture.directory.relative_to(capture.root) / "artifacts"
    client = MlflowClient()
    if not any(
        item.path.endswith("blue-behavior.json")
        for item in client.list_artifacts(run.info.run_id, artifact_path.as_posix())
    ):
        raise RuntimeError(f"Tracking behavior artifact is missing: {run.info.run_id}")
    result = {
        "trial": trial_id,
        "mode": mode,
        "model": model["id"],
        "episodes": outputs,
        "attempt_id": capture.attempt_id,
        "evaluation_id": capture.evaluation_id,
        "mlflow_run_id": run.info.run_id,
        "artifact_path": artifact_path.as_posix(),
        "seconds": time.perf_counter() - started,
    }
    with (root / "results" / f"{trial_id}.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(
        json.dumps(
            {"trial": trial_id, "completed": len(outputs), "seconds": result["seconds"], "run_id": run.info.run_id}
        ),
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--stage", choices=("smoke", "formal"), required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if len(os.sched_getaffinity(0)) > 10 or {device.platform for device in jax.devices()} != {"cpu"}:
        raise RuntimeError("This study requires CPU-only execution with at most ten logical CPUs")
    provenance = collect_provenance(expected_revision=args.revision, entrypoint=Path(__file__), source_roots=(HERE,))
    protocol = json.loads((HERE / "protocol.json").read_text())
    manifest = json.loads((root / "inputs" / "manifest.json").read_text())
    if manifest["protocol_sha256"] != sha(HERE / "protocol.json") or manifest["design_sha256"] != sha(
        HERE / "design.json"
    ):
        raise ValueError("Prepared inputs refer to a different protocol")
    models = manifest["policies"][:1] if args.stage == "smoke" else manifest["policies"]
    for model in models:
        for mode in MODES:
            run_trial(root, protocol, manifest, provenance, args.stage, model, mode)


if __name__ == "__main__":
    main()
