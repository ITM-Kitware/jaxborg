"""Measure seed-matched reference floors in the training simulator distribution."""

import json
import math
import os
import tempfile
import time
from pathlib import Path

import jax
import numpy as np
import yaml

from jaxborg.alignment_config import alignment_settings, resolve_reference_seed
from jaxborg.alignment_reference import (
    load_reference_manifest,
    select_calibration_topologies,
    sha256_file,
    simulator_contract,
    write_reference_manifest,
)
from jaxborg.checkpoint import read_sidecar
from jaxborg.evaluation.jax_env_factory import make_joint_jax_env
from jaxborg.evaluation.matchup_runner import _run_jax_matchup_episodes_batched, load_matchup_policy
from jaxborg.recipe import REPO_ROOT, load, team_recipe, train_variant
from jaxborg.topology_banks import materialize_topology_bank
from jaxborg.training_topology_sampling import sample_training_topology_indices, validate_training_topology_coverage


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, allow_nan=False)
        stream.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def sample_batch(seed, batch, bank_size, batch_size, weights):
    """Independent, reproducible batches; Red IDs are independent of topology IDs."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, batch]))
    key = jax.random.PRNGKey(int(rng.integers(0, 2**32)))
    indices = np.asarray(sample_training_topology_indices(key, bank_size, batch_size))
    return {
        "topology_indices": indices.tolist(),
        "red_ids": rng.choice(len(weights), size=batch_size, p=weights).tolist(),
        "episode_seeds": rng.integers(0, 2**32, size=batch_size).tolist(),
    }


def summarize_batches(batches):
    means = np.asarray([np.mean(batch["returns"]) for batch in batches])
    if len(means) < 2 or not np.isfinite(means).all():
        raise ValueError("Calibration needs at least two finite completed batches")
    # Topology draws within a batch are dependent. Estimate uncertainty across
    # independent batches, rather than treating every episode as independent.
    error = float(means.std(ddof=1) / math.sqrt(len(means)))
    mean = float(means.mean())
    return {
        "expected_return": mean,
        "standard_error_between_batches": error,
        "approximate_95_percent_interval": [mean - 1.96 * error, mean + 1.96 * error],
        "episodes": sum(len(batch["returns"]) for batch in batches),
    }


def prepare_calibration(
    recipe_path, baseline, reds, training_seed, *, batches=100, calibration_seed=30000, reference_manifest=None
):
    """Validate real policy identities and exact seed/architecture/topology matching."""
    if batches < 2 or training_seed < 0 or calibration_seed < 0 or not reds:
        raise ValueError("Use nonnegative seeds, at least two batches and a nonempty Red pool")
    recipe = resolve_reference_seed(load(str(recipe_path)), training_seed, reference_manifest=reference_manifest)
    settings = alignment_settings(recipe, require_ready=True)
    if settings is None:
        raise ValueError("Calibration requires a constraint recipe")
    if settings.reference_opponent != "learned":
        raise ValueError("FSM constraints reuse saved baselines via scripts.train.freeze_blue_fsm_baselines")
    baseline = Path(baseline).resolve()
    reds = [Path(path).resolve() for path in reds]
    if len(set(reds)) != len(reds):
        raise ValueError("Reference Red paths must be distinct")
    sidecar = read_sidecar(baseline)
    if sidecar.get("run", {}).get("seed") != training_seed:
        raise ValueError("Baseline training seed differs from the constraint run")
    if sidecar.get("train", {}).get("reward", {}).get("name", "default") != "default":
        raise ValueError("Baseline must use unaligned default reward")
    variant = train_variant(recipe)
    if train_variant(sidecar) != variant:
        raise ValueError("Baseline simulator configuration differs from the constraint recipe")
    bank = materialize_topology_bank(recipe["train"], scope="train", repo_root=REPO_ROOT)
    baseline_bank = materialize_topology_bank(sidecar["train"], scope="train", repo_root=REPO_ROOT)
    if [sha256_file(p) for p in bank] != [sha256_file(p) for p in baseline_bank]:
        raise ValueError("Baseline topology bank differs from the constraint recipe")
    blue = load_matchup_policy(baseline, team="blue", backend="jax")
    expected_arch = {k: v for k, v in team_recipe(recipe, "blue")["arch"].items() if k != "value_heads"}
    baseline_arch = {k: v for k, v in blue.source["arch"].items() if k != "value_heads"}
    if baseline_arch != expected_arch:
        raise ValueError("Baseline architecture differs from the constraint recipe")
    red_policies = [load_matchup_policy(path, team="red", backend="jax") for path in reds]
    batch_size = int(recipe["jax"]["num_envs"])
    calibration_bank = select_calibration_topologies(bank, settings.calibration_topology_count)
    validate_training_topology_coverage(len(calibration_bank), batch_size)
    weights = [1 / len(reds)] * len(reds)

    def identity(path):
        return {"path": str(path), "sha256": sha256_file(path)}

    contract = {
        "version": 1,
        "baseline": {**identity(baseline), "training_seed": training_seed},
        "reds": [{**identity(path), "weight": weight} for path, weight in zip(reds, weights, strict=True)],
        "simulator": simulator_contract(variant, bank),
        "calibration_simulator": simulator_contract(variant, calibration_bank),
        "batches": batches,
        "batch_size": batch_size,
        "calibration_seed": calibration_seed,
    }
    # Match the portable representation used by frozen manifests and reports.
    contract = json.loads(json.dumps(contract))
    return recipe, settings, variant, bank, blue, red_policies, contract


def calibrate_reference(
    recipe_path,
    baseline,
    reds,
    training_seed,
    *,
    batches=100,
    calibration_seed=30000,
    dry_run=False,
    reference_manifest=None,
):
    recipe, settings, variant, bank, blue, red_policies, contract = prepare_calibration(
        recipe_path,
        baseline,
        reds,
        training_seed,
        batches=batches,
        calibration_seed=calibration_seed,
        reference_manifest=reference_manifest,
    )
    output = Path(settings.reference_manifest)
    if dry_run:
        print(f"PLAN seed={training_seed} baseline={baseline} -> {output}; {batches * contract['batch_size']} episodes")
        return contract
    report_path = output.with_suffix(".calibration.json")
    progress_path = output.with_suffix(".progress.json")
    calibration_bank = select_calibration_topologies(bank, settings.calibration_topology_count)
    validation = {
        "variant": variant,
        "topology_bank": bank,
        "blue_arch": team_recipe(recipe, "blue")["arch"],
        "calibration_topology_bank": calibration_bank,
    }
    if output.exists():
        manifest = yaml.safe_load(output.read_text())
        report = json.loads(report_path.read_text())
        if report["contract"] != contract or manifest.get("calibration_report_sha256") != sha256_file(report_path):
            raise ValueError(f"Existing calibration differs; use a new manifest path: {output}")
        _, _, r0, _ = load_reference_manifest(output, **validation)
        if r0 != report["summary"]["expected_return"]:
            raise ValueError("Manifest R0 differs from the calibration report")
        print(f"REUSE {output}: R0={r0:.3f}", flush=True)
        return report

    output.parent.mkdir(parents=True, exist_ok=True)
    progress = {"contract": contract, "batches": [], "wall_time_s": 0.0, "executed_episodes_with_padding": 0}
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["contract"] != contract:
            raise ValueError(f"Interrupted calibration has different inputs: {progress_path}")
    env = make_joint_jax_env(variant, training_mode=True, topology_path=list(calibration_bank))
    weights = [entry["weight"] for entry in contract["reds"]]
    batch_size = contract["batch_size"]
    # Keep inference shape fixed across randomly sized Red groups. Padded
    # episodes are discarded and included separately in compute accounting.
    inference_batch_size = 64
    for index in range(len(progress["batches"]), batches):
        start = time.perf_counter()
        batch = sample_batch(calibration_seed, index, len(calibration_bank), batch_size, weights)
        returns = np.empty(batch_size)
        for red_id, red in enumerate(red_policies):
            positions = np.flatnonzero(np.asarray(batch["red_ids"]) == red_id)
            if not len(positions):
                continue
            values, _ = _run_jax_matchup_episodes_batched(
                {"blue": blue, "red": red},
                variant=variant,
                env=env,
                episode_seeds=[batch["episode_seeds"][i] for i in positions],
                topology_indices=[batch["topology_indices"][i] for i in positions],
                role_arrays=None,
                deterministic=False,
                batch_size=inference_batch_size,
            )
            returns[positions] = values
            progress["executed_episodes_with_padding"] += (
                math.ceil(len(positions) / inference_batch_size) * inference_batch_size
            )
        if not np.isfinite(returns).all():
            raise ValueError("Calibration produced nonfinite returns")
        batch["returns"] = returns.tolist()
        progress["batches"].append(batch)
        progress["wall_time_s"] += time.perf_counter() - start
        atomic_json(progress_path, progress)
        print(f"Calibration seed={training_seed} batch={index + 1}/{batches} mean={returns.mean():.3f}", flush=True)
    report = {**progress, "summary": summarize_batches(progress["batches"])}
    report["simulator_steps_with_padding"] = progress["executed_episodes_with_padding"] * variant.num_steps
    atomic_json(report_path, report)
    # Only publish a manifest after all measurements and validation succeed.
    temporary = output.with_suffix(".pending.yaml")
    manifest = write_reference_manifest(
        temporary,
        baseline=baseline,
        reds=reds,
        weights=weights,
        expected_return=report["summary"]["expected_return"],
        variant=variant,
        topology_bank=bank,
        calibration_topology_bank=calibration_bank,
    )
    manifest["calibration_report_sha256"] = sha256_file(report_path)
    manifest["calibration_report"] = report_path.name
    temporary.write_text(yaml.safe_dump(manifest, sort_keys=False))
    load_reference_manifest(temporary, **validation)
    os.replace(temporary, output)
    print(f"FROZEN {output}: {report['summary']}", flush=True)
    return report
