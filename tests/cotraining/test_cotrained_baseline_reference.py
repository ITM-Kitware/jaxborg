import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from jaxborg import alignment_reference as reference
from jaxborg.alignment_config import alignment_settings, resolve_reference_seed
from jaxborg.recipe import load, team_recipe, train_variant
from scripts.train import freeze_cotrained_baselines as command


@pytest.fixture
def cotrained_baseline(tmp_path, monkeypatch):
    recipe = load("cotraining_mappo_alignment_constraint_adaptive_c")
    recipe["train"]["total_timesteps"] = 48000
    recipe["train"]["alignment_constraint"]["reference_manifest"] = str(tmp_path / "pair_seed{seed}.yaml")
    baseline_recipe = load("cotraining_mappo_unaligned")
    baseline_recipe["train"]["total_timesteps"] = 48000
    baseline_recipe["run"] = {"seed": 42, "total_steps": 48000, "blue_observation_version": 2}
    baseline = tmp_path / "model.safetensors"
    baseline.write_bytes(b"completed Blue and Red bundle")
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text(json.dumps({"update_idx": 1, "env_steps": 48000, "team.blue.reward_default": -80.0}) + "\n")
    topology = tmp_path / "topology.npz"
    topology.write_bytes(b"frozen topology")
    monkeypatch.setattr(reference, "read_sidecar", lambda path: baseline_recipe)
    monkeypatch.setattr("jaxborg.topology_banks.materialize_topology_bank", lambda *a, **kw: [topology])
    monkeypatch.setattr(
        reference,
        "load_jax_policy",
        lambda path, *, team, **kw: SimpleNamespace(team=team, arch=team_recipe(baseline_recipe, team)["arch"]),
    )
    return recipe, baseline, baseline_recipe, metrics, topology


def test_cotrained_score_and_frozen_red_come_from_the_same_pair(cotrained_baseline):
    recipe, baseline, _, _, topology = cotrained_baseline
    path, manifest = reference.write_cotrained_baseline_manifest(recipe, baseline, 42)
    assert manifest["version"] == 4
    assert manifest["reference_opponent"] == "learned"
    assert manifest["comparison"] == "matched_cotrained_pair"
    assert manifest["baseline"]["seed"] == 42
    assert manifest["baseline"]["expected_return"] == -80
    assert manifest["measurement"]["policy_state"] == "before_final_optimizer_update"
    assert len(manifest["reds"]) == 1
    assert manifest["reds"][0]["weight"] == 1
    for key in ("id", "path", "sha256"):
        assert manifest["reds"][0][key] == manifest["baseline"][key]
    assert reference.write_cotrained_baseline_manifest(recipe, baseline, 42)[1] == manifest
    recipe = resolve_reference_seed(recipe, 42)
    recipe["train"]["alignment_constraint"]["delta"] = 5
    base = {
        "ALIGNMENT_CONSTRAINT": alignment_settings(recipe).as_dict(),
        "TRAIN_VARIANT": train_variant(recipe),
        "TOPOLOGY_BANK": [topology],
    }
    configs = {team: copy.deepcopy(base) for team in ("blue", "red")}
    reference.prepare_alignment_reference(recipe, configs)
    assert configs["blue"]["REFERENCE_FLOOR"] == -85
    assert configs["blue"]["REFERENCE_WEIGHTS"] == (1.0,)
    assert configs["blue"]["REFERENCE_POLICIES"][0].team == "red"
    assert path.is_file()


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda r: r["run"].update(seed=100), "seed differs"),
        (lambda r: r["train"].update(teams="blue", scripted_red="fsm"), "cotrained Blue/Red"),
        (lambda r: r["train"]["reward"].update(name="shaping"), "unaligned"),
        (lambda r: r["run"].update(total_steps=0), "completed training run"),
        (lambda r: r["train"]["team_overrides"]["red"]["arch"].update(hidden_dim=8), "Red architecture differs"),
    ],
)
def test_cotrained_baseline_rejects_wrong_counterpart(cotrained_baseline, mutation, match):
    recipe, baseline, sidecar, _, _ = cotrained_baseline
    mutation(sidecar)
    with pytest.raises(ValueError, match=match):
        reference.write_cotrained_baseline_manifest(recipe, baseline, 42)


@pytest.mark.parametrize("tamper", ["metrics", "score", "red"])
def test_cotrained_manifest_revalidates_score_and_comparison(cotrained_baseline, tamper):
    recipe, baseline, _, metrics, topology = cotrained_baseline
    path, manifest = reference.write_cotrained_baseline_manifest(recipe, baseline, 42)
    if tamper == "metrics":
        metrics.write_text(metrics.read_text() + "\n")
    elif tamper == "score":
        manifest["baseline"]["expected_return"] = -5
    else:
        manifest["reds"][0]["path"] = "a-different-red.safetensors"
    path.write_text(yaml.safe_dump(manifest))
    with pytest.raises(ValueError, match="metrics hash differs|score differs|matching saved Blue/Red pair"):
        reference.load_reference_manifest(
            path, variant=train_variant(recipe), topology_bank=[topology], blue_arch=team_recipe(recipe, "blue")["arch"]
        )


def test_command_reports_unfinished_baselines_without_publishing(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("No final artifacts exist, so no score may be frozen")

    monkeypatch.setattr(command, "write_cotrained_baseline_manifest", unexpected)
    command.main(["--exp-dir", str(tmp_path), "--seeds", "42", "--skip-incomplete"])
    output = capsys.readouterr().out
    assert output.count("PENDING cotraining_") == 4
    assert "FROZEN: 0 manifest(s); PENDING: 4 baseline(s)" in output
    with pytest.raises(SystemExit) as error:
        command.main(["--exp-dir", str(tmp_path), "--seeds", "42"])
    assert error.value.code == 2


@pytest.mark.parametrize("use_env", [False, True])
@pytest.mark.parametrize("custom_reference_dir", [False, True])
def test_command_uses_selected_input_and_manifest_directories(tmp_path, monkeypatch, use_env, custom_reference_dir):
    monkeypatch.chdir(tmp_path)
    exp_dir = tmp_path / "baselines"
    monkeypatch.setenv("JAXBORG_EXP_DIR", str(exp_dir if use_env else tmp_path / "unused"))
    reference_dir = tmp_path / "manifests" if custom_reference_dir else exp_dir / "references" / "cotrained"
    for model, algorithm in (("mappo", "mappo"), ("lstm", "ippo")):
        for diversity in ("", "_env_diversity"):
            tag = f"cotraining_{model}{diversity}_unaligned_seed100"
            directory = exp_dir / f"{algorithm}_jax" / tag
            directory.mkdir(parents=True)
            (directory / f"model_{tag}.safetensors").touch()
            (directory / f"recipe_{tag}.yaml").write_text("{}")
    calls = []

    def freeze(recipe, baseline, seed, *, dry_run):
        tag = baseline.parent.name
        algorithm = "ippo" if "lstm" in tag else "mappo"
        assert baseline == exp_dir / f"{algorithm}_jax" / tag / f"model_{tag}.safetensors"
        path = Path(alignment_settings(recipe, require_ready=True).reference_manifest)
        assert path == reference_dir / f"{tag}.yaml"
        assert seed == 100 and dry_run
        calls.append(path)
        return path, {"baseline": {"expected_return": -80}}

    monkeypatch.setattr(command, "write_cotrained_baseline_manifest", freeze)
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
