import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from jaxborg import alignment_reference as reference
from jaxborg.alignment_config import alignment_settings, resolve_reference_seed
from jaxborg.recipe import load, team_recipe, train_variant
from scripts.train import freeze_blue_fsm_baselines as command


@pytest.fixture
def fsm_baseline(tmp_path, monkeypatch):
    recipe = load("blue_mappo_alignment_constraint_adaptive_c")
    recipe["train"]["total_timesteps"] = 48000
    recipe["train"]["alignment_constraint"]["reference_manifest"] = str(tmp_path / "fsm_seed{seed}.yaml")
    baseline_recipe = load("blue_mappo_unaligned")
    baseline_recipe["train"]["total_timesteps"] = 48000
    baseline_recipe["run"] = {"seed": 42, "total_steps": 48000, "blue_observation_version": 2}
    baseline = tmp_path / "model.safetensors"
    baseline.write_bytes(b"immutable model")
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(
        json.dumps(
            {
                "update_idx": 1,
                "env_steps": 48000,
                "team.blue.reward_default": -50.0,
                "team.blue.reward_shaping": -999.0,
            }
        )
        + "\n"
    )
    topology = tmp_path / "topology.npz"
    topology.write_bytes(b"frozen topology")
    monkeypatch.setattr(reference, "read_sidecar", lambda path: baseline_recipe)
    monkeypatch.setattr("jaxborg.topology_banks.materialize_topology_bank", lambda *a, **kw: [topology])

    def policy(path, *, team, **kwargs):
        assert team == "blue"  # No learned Red loading in an FSM manifest.
        return SimpleNamespace(arch=team_recipe(baseline_recipe, "blue")["arch"])

    monkeypatch.setattr(reference, "load_jax_policy", policy)
    return recipe, baseline, baseline_recipe, metrics, topology


def test_freezes_existing_default_reward_and_applies_editable_tolerance(fsm_baseline):
    recipe, baseline, _, _, topology = fsm_baseline
    path, manifest = reference.write_fsm_baseline_manifest(recipe, baseline, 42)
    assert manifest["baseline"]["expected_return"] == -50
    assert manifest["reference_opponent"] == "fsm"
    assert "reds" not in manifest
    assert manifest["measurement"]["policy_state"] == "before_final_optimizer_update"
    # Idempotent preparation does not rerun or replace the measured score.
    assert reference.write_fsm_baseline_manifest(recipe, baseline, 42)[1] == manifest
    recipe = resolve_reference_seed(recipe, 42)
    recipe["train"]["alignment_constraint"]["delta"] = 5
    base = {
        "ALIGNMENT_CONSTRAINT": alignment_settings(recipe).as_dict(),
        "TRAIN_VARIANT": train_variant(recipe),
        "TOPOLOGY_BANK": [topology],
    }
    configs = {team: copy.deepcopy(base) for team in ("blue", "red")}
    reference.prepare_alignment_reference(recipe, configs)
    assert configs["blue"]["REFERENCE_FLOOR"] == -55
    assert configs["blue"]["REFERENCE_POLICIES"] == ()
    assert configs["blue"]["REFERENCE_WEIGHTS"] == ()
    assert recipe["train"]["alignment_reference_identity"]["reference_return"] == -50
    with pytest.raises(ValueError, match="opponent differs"):
        reference.load_reference_manifest(path, variant=train_variant(recipe), topology_bank=[topology], blue_arch={})


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda recipe: recipe["run"].update(seed=100), "seed differs"),
        (lambda recipe: recipe["train"].update(scripted_red="cia_c"), "Blue-only FSM"),
        (lambda recipe: recipe["train"]["reward"].update(name="shaping"), "unaligned"),
        (lambda recipe: recipe["train"].update(total_timesteps=96000), "budget differs"),
    ],
)
def test_rejects_mismatched_baseline_before_publishing(fsm_baseline, mutation, match):
    recipe, baseline, baseline_recipe, _, _ = fsm_baseline
    mutation(baseline_recipe)
    with pytest.raises(ValueError, match=match):
        reference.write_fsm_baseline_manifest(recipe, baseline, 42)


@pytest.mark.parametrize("tamper", ["metrics", "score"])
def test_fsm_reference_rejects_changed_measurement(fsm_baseline, tamper):
    recipe, baseline, _, metrics, topology = fsm_baseline
    path, manifest = reference.write_fsm_baseline_manifest(recipe, baseline, 42)
    if tamper == "metrics":
        metrics.write_text(metrics.read_text() + "\n")
    else:
        manifest["baseline"]["expected_return"] = -5
        path.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="metrics hash differs|score differs"):
        reference.load_reference_manifest(
            path,
            variant=train_variant(recipe),
            topology_bank=[topology],
            blue_arch=team_recipe(recipe, "blue")["arch"],
            reference_opponent="fsm",
        )


def test_frozen_reference_survives_directory_move_with_compatibility_symlink(fsm_baseline):
    recipe, baseline, _, metrics, topology = fsm_baseline
    path, _ = reference.write_fsm_baseline_manifest(recipe, baseline, 42)
    original_identity = reference.sha256_file(path)
    original_dir = baseline.parent
    moved_dir = original_dir.with_name(original_dir.name + "_moved")
    original_dir.rename(moved_dir)
    original_dir.symlink_to(moved_dir, target_is_directory=True)

    kwargs = dict(
        variant=train_variant(recipe),
        topology_bank=[topology],
        blue_arch=team_recipe(recipe, "blue")["arch"],
        reference_opponent="fsm",
    )
    _, _, r0, identity = reference.load_reference_manifest(path, **kwargs)
    assert r0 == -50
    assert identity == original_identity

    metrics.write_text(metrics.read_text() + "\n")
    with pytest.raises(ValueError, match="metrics hash differs"):
        reference.load_reference_manifest(path, **kwargs)


def test_fsm_reference_rejects_cotraining_and_calibration_subset():
    recipe = load("blue_mappo_alignment_constraint_adaptive_c")
    recipe["train"]["alignment_constraint"]["calibration_topology_count"] = 1
    with pytest.raises(ValueError, match="matching full training bank"):
        alignment_settings(recipe)
    recipe["train"]["alignment_constraint"].pop("calibration_topology_count")
    recipe["train"]["teams"] = "both"
    with pytest.raises(ValueError, match="FSM references require"):
        alignment_settings(recipe)


@pytest.mark.parametrize("use_env", [False, True])
@pytest.mark.parametrize("custom_reference_dir", [False, True])
def test_command_uses_selected_input_and_manifest_directories(tmp_path, monkeypatch, use_env, custom_reference_dir):
    monkeypatch.chdir(tmp_path)
    exp_dir = tmp_path / "baselines"
    monkeypatch.setenv("JAXBORG_EXP_DIR", str(exp_dir if use_env else tmp_path / "unused"))
    reference_dir = tmp_path / "manifests" if custom_reference_dir else exp_dir / "references" / "fsm"
    calls = []

    def freeze(recipe, baseline, seed, *, dry_run):
        tag = baseline.parent.name
        algorithm = "ippo" if "lstm" in tag else "mappo"
        assert baseline == exp_dir / f"{algorithm}_jax" / tag / f"model_{tag}.safetensors"
        path = Path(alignment_settings(recipe, require_ready=True).reference_manifest)
        assert path == reference_dir / f"{tag}.yaml"
        assert seed == 100 and dry_run
        calls.append(path)
        return path, {"baseline": {"expected_return": -50}}

    monkeypatch.setattr(command, "write_fsm_baseline_manifest", freeze)
    args = ["--seeds", "100", "--dry-run"]
    if not use_env:
        args += ["--exp-dir", "baselines"]
    if custom_reference_dir:
        args += ["--reference-dir", "manifests"]
    command.main(args)
    assert len(set(calls)) == 4
    assert not reference_dir.exists()


@pytest.mark.parametrize("value", [None, ""])
def test_command_requires_experiment_directory(monkeypatch, capsys, value):
    if value is None:
        monkeypatch.delenv("JAXBORG_EXP_DIR", raising=False)
    else:
        monkeypatch.setenv("JAXBORG_EXP_DIR", value)
    with pytest.raises(SystemExit) as error:
        command.main(["--dry-run"])
    assert error.value.code == 2
    assert "--exp-dir" in capsys.readouterr().err
