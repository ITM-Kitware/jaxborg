"""Content-addressed, frozen reference policies and calibration manifests."""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path

import yaml

from jaxborg.checkpoint import load_jax_policy, read_sidecar


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def simulator_contract(variant, topology_bank):
    return {
        "variant": asdict(variant),
        "topology_sha256": [sha256_file(path) for path in topology_bank],
        "training_mode": True,
        "topology_sampling": "uniform_without_replacement_per_batch",
        "role_assignment": "random_per_episode",
        "policy_actions": "stochastic",
    }


def _architecture(arch):
    return {key: value for key, value in arch.items() if key != "value_heads"}


def select_calibration_topologies(topology_bank, count=None):
    """An explicit subset changes the baseline benchmark, not reference training."""
    if count is None:
        return tuple(topology_bank)
    if not 0 < count <= len(topology_bank):
        raise ValueError("calibration_topology_count exceeds the training topology bank")
    return tuple(topology_bank[:count])


def load_reference_manifest(
    path, *, variant, topology_bank, blue_arch, calibration_topology_bank=None, reference_opponent="learned"
):
    """Validate actual files on every launch, including resume; never trust paths alone."""
    from jaxborg.actions.action_defs import BLUE_ALLOW_TRAFFIC_END
    from jaxborg.actions.red_policy import RED_POLICY_ACTION_DIM
    from jaxborg.blue_observation_contract import blue_obs_size
    from jaxborg.constants import RED_OBS_SIZE

    path = Path(path)
    data = path.read_bytes()
    manifest = yaml.safe_load(data)
    if not isinstance(manifest, dict) or manifest.get("version") not in (1, 2, 3, 4):
        raise ValueError("reference manifest must have version: 1, 2, 3 or 4")
    if manifest.get("reference_opponent", "learned") != reference_opponent:
        raise ValueError("reference manifest opponent differs from the configured constraint")
    if manifest.get("simulator") != simulator_contract(variant, topology_bank):
        raise ValueError("reference manifest simulator/topology bank differs from training")
    calibration_bank = topology_bank if calibration_topology_bank is None else calibration_topology_bank
    calibration_contract = simulator_contract(variant, calibration_bank)
    measured_contract = manifest.get("calibration_simulator") if manifest["version"] == 2 else manifest["simulator"]
    if measured_contract != calibration_contract:
        raise ValueError("reference manifest calibration topology bank differs from the configured baseline benchmark")

    def checked_entry(item, team):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"].strip():
            raise ValueError(f"reference {team} requires a checkpoint id")
        if not isinstance(item.get("path"), str) or not item["path"].strip():
            raise ValueError(f"reference {team} requires a checkpoint path")
        checkpoint = Path(item["path"]).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = path.parent / checkpoint
        if sha256_file(checkpoint) != item.get("sha256"):
            raise ValueError(f"reference {team} checkpoint hash differs: {checkpoint}")
        return load_jax_policy(
            checkpoint,
            team=team,
            **(
                {"expected_obs_dim": RED_OBS_SIZE, "expected_action_dim": RED_POLICY_ACTION_DIM}
                if team == "red"
                else {
                    "expected_obs_dim": blue_obs_size(variant.cage4_enhanced_obs, variant.blue_observation_version),
                    "expected_action_dim": BLUE_ALLOW_TRAFFIC_END,
                }
            ),
        )

    baseline = manifest.get("baseline", {})
    blue = checked_entry(baseline, "blue")
    if _architecture(blue.arch) != _architecture(blue_arch):
        raise ValueError("reference baseline Blue architecture differs from training")
    r0 = baseline.get("expected_return")
    if isinstance(r0, bool) or not isinstance(r0, (int, float)) or not math.isfinite(r0):
        raise ValueError("reference baseline expected_return must be a calibrated finite R0")
    identity = hashlib.sha256(data).hexdigest()
    if manifest["version"] in (3, 4):
        source = manifest.get("measurement", {})
        metrics_path = Path(source["path"])
        if sha256_file(metrics_path) != source.get("sha256"):
            raise ValueError("Saved baseline metrics hash differs")
        measurement = final_training_measurement(metrics_path, source["total_steps"], source["num_envs"])
        # A compatibility symlink may redirect a frozen manifest after moving
        # its experiment directory. Compare canonical paths while retaining
        # every content hash and the original manifest identity.
        expected_measurement = {**source, "path": str(metrics_path.resolve())}
        if measurement != expected_measurement or r0 != measurement["value"]:
            raise ValueError("Saved baseline score differs from the recorded training measurement")
        sidecar = read_sidecar(Path(baseline["path"]))
        if sidecar.get("run", {}).get("seed") != baseline.get("seed"):
            raise ValueError("Saved baseline seed differs from the saved model")
        if manifest["version"] == 4:
            reds = manifest.get("reds", [])
            if (
                reference_opponent != "learned"
                or manifest.get("comparison") != "matched_cotrained_pair"
                or sidecar.get("train", {}).get("teams") != "both"
                or sidecar.get("train", {}).get("scripted_red") is not None
                or len(reds) != 1
                or any(reds[0].get(key) != baseline.get(key) for key in ("id", "path", "sha256"))
                or reds[0].get("weight") != 1.0
            ):
                raise ValueError("Cotrained baseline must use the matching saved Blue/Red pair")
    if reference_opponent == "fsm":
        if manifest["version"] != 3 or manifest.get("reds"):
            raise ValueError("FSM baseline manifests use version 3 and contain no learned Reds")
        return (), (), float(r0), identity
    reds = manifest.get("reds")
    if not isinstance(reds, list) or not reds:
        raise ValueError("reference manifest needs a nonempty reds pool")
    if len({item.get("id") for item in reds}) != len(reds):
        raise ValueError("reference Red checkpoint ids must be unique")
    weights = [item.get("weight") for item in reds]
    if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("reference Red sampling weights must be finite and positive")
    entries = tuple(checked_entry(item, "red") for item in reds)
    return entries, tuple(w / sum(weights) for w in weights), float(r0), identity


def prepare_alignment_reference(recipe, configs):
    """Freeze calibration identity into the recipe before resume validation/export."""
    from jaxborg.recipe import team_recipe

    raw = configs["blue"].get("ALIGNMENT_CONSTRAINT")
    if raw is None:
        return
    base = configs["blue"]
    entries, weights, r0, identity = load_reference_manifest(
        raw["reference_manifest"],
        variant=base["TRAIN_VARIANT"],
        topology_bank=base["TOPOLOGY_BANK"],
        blue_arch=team_recipe(recipe, "blue")["arch"],
        calibration_topology_bank=select_calibration_topologies(
            base["TOPOLOGY_BANK"], raw.get("calibration_topology_count")
        ),
        reference_opponent=raw.get("reference_opponent", "learned"),
    )
    floor = r0 - raw["delta"]
    contract = {"manifest_sha256": identity, "reference_return": r0, "floor": floor}
    # Full-state checkpoints compare this along with every other training setting.
    recipe["train"]["alignment_reference_identity"] = contract
    for config in configs.values():
        config.update(REFERENCE_POLICIES=entries, REFERENCE_WEIGHTS=weights, REFERENCE_FLOOR=floor)
    return contract


def write_reference_manifest(
    path, *, baseline, reds, weights, expected_return, variant, topology_bank, calibration_topology_bank=None
):
    """Record a measured baseline; calibration rollouts are a separate experiment cost."""
    if not math.isfinite(expected_return) or not reds or len(reds) != len(weights):
        raise ValueError("provide a finite measured return and one weight per reference Red")

    def entry(checkpoint):
        checkpoint = Path(checkpoint).expanduser().resolve()
        return {"id": checkpoint.stem, "path": str(checkpoint), "sha256": sha256_file(checkpoint)}

    manifest = {
        "version": 1,
        "baseline": {**entry(baseline), "expected_return": float(expected_return)},
        "reds": [{**entry(red), "weight": weight} for red, weight in zip(reds, weights, strict=True)],
        "simulator": simulator_contract(variant, topology_bank),
    }
    if calibration_topology_bank is not None:
        manifest["version"] = 2
        manifest["calibration_simulator"] = simulator_contract(variant, calibration_topology_bank)
    # Normalize dataclass tuples into portable JSON/YAML arrays.
    manifest = json.loads(json.dumps(manifest))
    Path(path).write_text(yaml.safe_dump(manifest, sort_keys=False))
    return manifest


def final_training_measurement(path, total_steps, num_envs):
    """Reuse the observed final rollout; do not label it a fresh fixed-policy evaluation."""
    path = Path(path).resolve()
    last = None
    with path.open() as stream:
        for line in stream:
            if line.strip():
                last = json.loads(line)
    if last is None or last.get("env_steps") != total_steps:
        raise ValueError("Baseline metrics do not end at the completed model's training step")
    value = last.get("team.blue.reward_default")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Baseline metrics need a finite unshaped default episode reward")
    return {
        "kind": "final_training_rollout_mean",
        "policy_state": "before_final_optimizer_update",
        "path": str(path),
        "sha256": sha256_file(path),
        "metric": "team.blue.reward_default",
        "value": float(value),
        "update": last["update_idx"],
        "total_steps": total_steps,
        "num_envs": num_envs,
    }


def write_fsm_baseline_manifest(recipe, baseline, seed, *, dry_run=False):
    """Freeze an existing unaligned FSM training score matched by seed/model/bank."""
    return _write_training_baseline_manifest(recipe, baseline, seed, cotrained=False, dry_run=dry_run)


def write_cotrained_baseline_manifest(recipe, baseline, seed, *, dry_run=False):
    """Reuse the matching unaligned pair's score, with its final Red as reference.

    The saved score precedes the last optimizer update of both policies; the
    reference policy is the exported final Red. This is an empirical training
    baseline, not a fresh fixed-policy calibration.
    """
    return _write_training_baseline_manifest(recipe, baseline, seed, cotrained=True, dry_run=dry_run)


def _write_training_baseline_manifest(recipe, baseline, seed, *, cotrained, dry_run):
    from jaxborg.alignment_config import alignment_settings, resolve_reference_seed
    from jaxborg.recipe import REPO_ROOT, team_recipe, train_variant
    from jaxborg.topology_banks import materialize_topology_bank

    recipe = resolve_reference_seed(recipe, seed)
    settings = alignment_settings(recipe, require_ready=True)
    opponent = "learned" if cotrained else "fsm"
    if settings.reference_opponent != opponent:
        raise ValueError(f"Baseline reuse requires reference_opponent: {opponent}")
    if cotrained and (recipe["train"].get("teams") != "both" or recipe["train"].get("scripted_red") is not None):
        raise ValueError("Cotrained baseline reuse requires cotraining")
    if settings.calibration_topology_count is not None:
        raise ValueError("Saved baseline reuse requires the matching full training bank")
    baseline = Path(baseline).resolve()
    sidecar = read_sidecar(baseline)
    train = sidecar["train"]
    if sidecar["run"]["seed"] != seed:
        raise ValueError("Baseline training seed differs from the constraint run")
    if cotrained and (train.get("teams") != "both" or train.get("scripted_red") is not None):
        raise ValueError("Baseline must be a cotrained Blue/Red run")
    if not cotrained and (train.get("teams") != "blue" or train.get("scripted_red") != "fsm"):
        raise ValueError("Baseline must be a Blue-only FSM run")
    if train.get("reward", {}).get("name", "default") != "default" or train.get("alignment_constraint"):
        raise ValueError("Baseline must be unaligned with default reward")
    if train["total_timesteps"] != recipe["train"]["total_timesteps"]:
        raise ValueError("Baseline training budget differs from constraint training")
    variant = train_variant(recipe)
    if train_variant(sidecar) != variant:
        raise ValueError("Baseline simulator differs from constraint training")
    bank = materialize_topology_bank(recipe["train"], scope="train", repo_root=REPO_ROOT)
    baseline_bank = materialize_topology_bank(train, scope="train", repo_root=REPO_ROOT)
    if [sha256_file(p) for p in bank] != [sha256_file(p) for p in baseline_bank]:
        raise ValueError("Baseline topology bank differs from constraint training")
    blue_arch = team_recipe(recipe, "blue")["arch"]
    if _architecture(team_recipe(sidecar, "blue")["arch"]) != _architecture(blue_arch):
        raise ValueError("Baseline architecture differs from constraint training")
    if cotrained and _architecture(team_recipe(sidecar, "red")["arch"]) != _architecture(
        team_recipe(recipe, "red")["arch"]
    ):
        raise ValueError("Baseline Red architecture differs from constraint training")
    steps = sidecar["run"]["total_steps"]
    rollout_steps = train["episode_length"] * sidecar["jax"]["num_envs"]
    if steps != train["total_timesteps"] // rollout_steps * rollout_steps:
        raise ValueError("Baseline must be a completed training run")
    measurement = final_training_measurement(baseline.parent / "metrics.jsonl", steps, sidecar["jax"]["num_envs"])
    manifest = {
        "version": 4 if cotrained else 3,
        "reference_opponent": opponent,
        "baseline": {
            "id": baseline.stem,
            "path": str(baseline),
            "sha256": sha256_file(baseline),
            "seed": seed,
            "expected_return": measurement["value"],
        },
        "measurement": measurement,
        "simulator": simulator_contract(variant, bank),
    }
    if cotrained:
        manifest["comparison"] = "matched_cotrained_pair"
        manifest["reds"] = [{**{key: manifest["baseline"][key] for key in ("id", "path", "sha256")}, "weight": 1.0}]
    manifest = json.loads(json.dumps(manifest))
    output = Path(settings.reference_manifest)
    if dry_run:
        return output, manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and yaml.safe_load(output.read_text()) != manifest:
        raise ValueError(f"Existing baseline manifest differs; use a fresh path: {output}")
    temporary = output.with_suffix(".pending.yaml")
    temporary.write_text(yaml.safe_dump(manifest, sort_keys=False))
    load_reference_manifest(
        temporary, variant=variant, topology_bank=bank, blue_arch=blue_arch, reference_opponent=opponent
    )
    temporary.replace(output)
    return output, manifest
