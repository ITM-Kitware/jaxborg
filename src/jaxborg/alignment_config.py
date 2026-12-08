"""Opt-in constrained alignment; omitted settings preserve the bonus game."""

import copy
import math
from dataclasses import asdict, dataclass
from pathlib import Path


def resolve_reference_seed(recipe, seed, *, reference_manifest=None):
    """Bind a manifest to this run; CLI overrides are relative to the caller's directory."""
    resolved = copy.deepcopy(recipe)
    constraint = resolved.get("train", {}).get("alignment_constraint")
    if reference_manifest is not None:
        if not isinstance(constraint, dict) or resolved["train"].get("alignment_reward_type") != "constraint":
            raise ValueError("--reference-manifest requires a constraint recipe")
        if not str(reference_manifest).strip():
            raise ValueError("--reference-manifest must be a nonempty path")
        constraint["reference_manifest"] = str(Path(str(reference_manifest).format(seed=seed)).expanduser().resolve())
    elif constraint and constraint.get("reference_manifest"):
        constraint["reference_manifest"] = constraint["reference_manifest"].format(seed=seed)
    return resolved


@dataclass(frozen=True)
class AlignmentConstraint:
    target: str = "C"
    reference_manifest: str | None = None
    reference_opponent: str = "learned"
    calibration_topology_count: int | None = None
    delta: float = 50.0
    reference_fraction: float = 0.25
    multiplier_mode: str = "adaptive"
    initial_multiplier: float = 1.0
    dual_lr: float = 0.05
    multiplier_cap: float | None = None
    attribute_gae_lambda: float = 0.95
    reference_gae_lambda: float = 0.95

    def __post_init__(self):
        if self.reference_opponent not in ("learned", "fsm"):
            raise ValueError("reference_opponent must be learned or fsm")
        if self.calibration_topology_count is not None and (
            isinstance(self.calibration_topology_count, bool)
            or not isinstance(self.calibration_topology_count, int)
            or self.calibration_topology_count < 1
        ):
            raise ValueError("calibration_topology_count must be a positive integer or null for the full bank")
        if self.target not in ("C", "I", "A"):
            raise ValueError("alignment_constraint.target must be C, I or A")
        if self.multiplier_mode not in ("fixed", "adaptive"):
            raise ValueError("alignment_constraint.multiplier_mode must be fixed or adaptive")
        if self.reference_manifest is not None and (
            not isinstance(self.reference_manifest, str) or not self.reference_manifest.strip()
        ):
            raise ValueError("alignment_constraint.reference_manifest must be a path or null pending calibration")
        for key in (
            "delta",
            "reference_fraction",
            "initial_multiplier",
            "dual_lr",
            "attribute_gae_lambda",
            "reference_gae_lambda",
            "multiplier_cap",
        ):
            value = getattr(self, key)
            if key == "multiplier_cap" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"alignment_constraint.{key} must be finite and non-negative")
        if not 0 < self.reference_fraction < 1:
            raise ValueError("alignment_constraint.reference_fraction must be strictly between zero and one")
        if max(self.attribute_gae_lambda, self.reference_gae_lambda) > 1:
            raise ValueError("alignment_constraint GAE lambdas must be in [0, 1]")
        if self.multiplier_cap is not None and (
            self.multiplier_cap <= 0 or self.initial_multiplier > self.multiplier_cap
        ):
            raise ValueError("multiplier_cap must be positive and at least initial_multiplier")

    def reference_envs(self, num_envs):
        count = num_envs * self.reference_fraction
        if not math.isclose(count, round(count)) or not 0 < round(count) < num_envs:
            raise ValueError("reference_fraction * num_envs must be an integer, with both rollout sources nonempty")
        return round(count)

    def as_dict(self):
        return asdict(self)


def alignment_settings(recipe, *, require_ready=False):
    train = recipe.get("train", {})
    mode = train.get("alignment_reward_type", "bonus")
    if mode not in ("bonus", "constraint"):
        raise ValueError("train.alignment_reward_type must be bonus or constraint")
    raw = train.get("alignment_constraint")
    if mode == "bonus":
        if raw is not None:
            raise ValueError("alignment_constraint requires alignment_reward_type: constraint")
        return None
    if not isinstance(raw, dict):
        raise ValueError("constraint alignment requires train.alignment_constraint")
    unknown = set(raw) - set(AlignmentConstraint.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown alignment_constraint settings: {sorted(unknown)}")
    settings = AlignmentConstraint(**raw)
    blue_only = train.get("teams") == "blue" and train.get("scripted_red") == "fsm"
    if settings.reference_opponent == "fsm" and not blue_only:
        raise ValueError("FSM references require teams: blue and scripted_red: fsm")
    if settings.reference_opponent == "fsm" and settings.calibration_topology_count is not None:
        raise ValueError("FSM baseline reuse uses the matching full training bank; omit calibration_topology_count")
    if (train.get("teams") != "both" and not blue_only) or recipe.get("algorithm") not in ("ippo", "mappo"):
        raise ValueError(
            "constraint alignment requires JAX IPPO/MAPPO with teams: both or teams: blue, scripted_red: fsm"
        )
    if train.get("opponent_population") is not None or train.get("adaptive_updates") is not None:
        raise ValueError("constraint alignment cannot combine opponent_population or adaptive_updates")
    if train.get("reward", {}).get("name", "default") != "default":
        raise ValueError("constraint alignment uses raw components; set train.reward.name: default")
    if train.get("update_every", {}).get("blue", 1) != 1:
        raise ValueError("constraint alignment requires Blue updating every rollout")
    from jaxborg.recipe import team_recipe, train_variant

    if not train_variant(recipe).resilience_roles:
        raise ValueError("constraint alignment requires a variant with resilience_roles")
    if train.get("episode_length") != train_variant(recipe).num_steps:
        raise ValueError("constraint alignment episode_length must match the simulator finite horizon")
    if any(train.get(key) is not None for key in ("mission_bank", "phase_boundary_bank", "phase_rewards_bank")):
        raise ValueError("constraint alignment does not support mission or phase banks")
    if not (train.get("topology_generation") or train.get("topology_bank")):
        raise ValueError("constraint alignment requires a frozen training topology bank")
    settings.reference_envs(int(recipe.get("jax", {}).get("num_envs", 1024)))
    for team in ("blue", "red"):
        resolved = team_recipe(recipe, team)
        core, arch = resolved["core"], resolved["arch"]
        if arch["name"] not in ("mappo", "recurrent") or (arch["name"] == "recurrent" and arch.get("cell") != "lstm"):
            raise ValueError("constraint alignment supports MAPPO and IPPO-LSTM policies")
        if team == "red" and arch.get("value_heads", 1) != 1:
            raise ValueError("constraint Red uses one target value head")
        if core.get("gamma") != 1 or core.get("norm_rewards", False) or core.get("reward_scale", 1) != 1:
            raise ValueError("constraint alignment requires gamma: 1, norm_rewards: false, reward_scale: 1")
    if require_ready and settings.reference_manifest is None:
        raise ValueError(
            "Calibrate R0 and create a frozen reference manifest, then pass --reference-manifest "
            "or set alignment_constraint.reference_manifest"
        )
    if require_ready and settings.reference_manifest and "{seed}" in settings.reference_manifest:
        raise ValueError("Calibrate R0 for each seed and resolve the reference_manifest {seed} before projection")
    if settings.reference_manifest:
        path = Path(settings.reference_manifest).expanduser()
        if not path.is_absolute():
            source = recipe.get("__source_path__") or recipe.get("meta", {}).get("source_path")
            path = (Path(source).resolve().parent if source else Path.cwd()) / path
        settings = AlignmentConstraint(**{**settings.as_dict(), "reference_manifest": str(path.resolve())})
    return settings
