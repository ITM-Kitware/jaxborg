import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from jaxborg import alignment_calibration as calibration
from jaxborg.alignment_config import AlignmentConstraint, alignment_settings, resolve_reference_seed
from jaxborg.alignment_reference import load_reference_manifest, select_calibration_topologies, write_reference_manifest
from jaxborg.recipe import load, train_variant


@pytest.mark.parametrize("seed", [42, 100, 200])
@pytest.mark.parametrize("model", ["mappo", "lstm"])
@pytest.mark.parametrize("diversity", ["", "_env_diversity"])
def test_c_seed_resolution_preserves_configurable_tolerance_and_training_bank(seed, model, diversity, tmp_path):
    original = load(f"blue_{model}{diversity}_alignment_constraint_adaptive_c")
    original["train"]["alignment_constraint"]["delta"] = 5.0
    template = tmp_path / f"blue_{model}{diversity}_unaligned_seed{{seed}}.yaml"
    resolved = resolve_reference_seed(original, seed, reference_manifest=template)
    settings = alignment_settings(resolved, require_ready=True)
    assert settings.reference_manifest.endswith(f"blue_{model}{diversity}_unaligned_seed{seed}.yaml")
    assert original["train"]["alignment_constraint"]["reference_manifest"] is None
    assert settings.delta == 5.0
    assert settings.reference_opponent == "fsm"
    assert settings.calibration_topology_count is None
    assert resolved["train"]["topology_generation"]["count"] == (100 if diversity else 1)


def test_sampling_keeps_full_batch_topologies_unique_and_red_mixture_reproducible():
    batch = calibration.sample_batch(31415, 0, 100, 96, [1 / 3] * 3)
    assert batch == calibration.sample_batch(31415, 0, 100, 96, [1 / 3] * 3)
    assert len(set(batch["topology_indices"])) == 96
    assert set(batch["red_ids"]) == {0, 1, 2}
    assert batch != calibration.sample_batch(31415, 1, 100, 96, [1 / 3] * 3)
    assert set(calibration.sample_batch(31415, 0, 1, 96, [1])["topology_indices"]) == {0}
    with pytest.raises(ValueError, match="without-replacement"):
        calibration.sample_batch(31415, 0, 10, 96, [1])


def test_uncertainty_uses_independent_batches():
    result = calibration.summarize_batches([{"returns": [-10, -20]}, {"returns": [-20, -30]}])
    assert result["expected_return"] == -20
    assert result["standard_error_between_batches"] == 5
    assert result["episodes"] == 4


def test_wrong_seed_rejected_before_loading_policies(monkeypatch, tmp_path):
    recipe = load("blue_mappo_alignment_constraint_adaptive_c")
    recipe["train"]["alignment_constraint"]["reference_opponent"] = "learned"
    monkeypatch.setattr(calibration, "load", lambda path: recipe)
    monkeypatch.setattr(calibration, "read_sidecar", lambda path: {"run": {"seed": 42}})
    with pytest.raises(ValueError, match="Baseline training seed differs"):
        calibration.prepare_calibration(
            "blue_mappo_alignment_constraint_adaptive_c",
            "unused",
            ["red"],
            100,
            reference_manifest=tmp_path / "reference.yaml",
        )


def test_fsm_recipe_rejects_learned_red_calibration(tmp_path):
    with pytest.raises(ValueError, match="FSM constraints reuse saved baselines"):
        calibration.prepare_calibration(
            "blue_mappo_alignment_constraint_adaptive_c",
            "unused",
            ["red"],
            42,
            reference_manifest=tmp_path / "reference.yaml",
        )


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_invalid_calibration_topology_count(count):
    with pytest.raises(ValueError, match="calibration_topology_count"):
        AlignmentConstraint(calibration_topology_count=count)


def test_subset_manifest_requires_explicit_matching_calibration_bank(tmp_path):
    variant = train_variant(load("blue_mappo_alignment_constraint_adaptive_c"))
    files = []
    for name in ("baseline", "red", "topology0", "topology1"):
        path = tmp_path / name
        path.write_text(name)
        files.append(path)
    baseline, red, *bank = files
    output = tmp_path / "manifest.yaml"
    write_reference_manifest(
        output,
        baseline=baseline,
        reds=[red],
        weights=[1],
        expected_return=-100,
        variant=variant,
        topology_bank=bank,
        calibration_topology_bank=bank[:1],
    )
    manifest = yaml.safe_load(output.read_text())
    assert manifest["version"] == 2
    assert len(manifest["simulator"]["topology_sha256"]) == 2
    assert len(manifest["calibration_simulator"]["topology_sha256"]) == 1
    # Reject the measurement-distribution mismatch before loading policy bytes.
    with pytest.raises(ValueError, match="calibration topology bank"):
        load_reference_manifest(output, variant=variant, topology_bank=bank, blue_arch={})
    assert select_calibration_topologies(bank, 1) == (bank[0],)
    with pytest.raises(ValueError, match="exceeds"):
        select_calibration_topologies(bank, 3)


def test_calibration_uses_training_mode_resumes_and_freezes_measured_returns(tmp_path, monkeypatch):
    recipe = load("blue_mappo_alignment_constraint_adaptive_c")
    variant = replace(train_variant(recipe), num_steps=2)
    output = tmp_path / "reference.yaml"
    baseline, red, topology = [tmp_path / name for name in ("blue", "red", "topology")]
    for path in (baseline, red, topology):
        path.write_text(path.name)
    contract = {"batch_size": 4, "reds": [{"weight": 1.0}], "calibration_seed": 30}

    def prepare(*args, **kwargs):
        assert kwargs["reference_manifest"] == output
        return (
            recipe,
            SimpleNamespace(reference_manifest=str(output), calibration_topology_count=1),
            variant,
            [topology],
            "blue-policy",
            ["red-policy"],
            contract,
        )

    monkeypatch.setattr(calibration, "prepare_calibration", prepare)

    def environment(v, **kwargs):
        assert v == variant
        assert kwargs == {"training_mode": True, "topology_path": [topology]}
        return "training-environment"

    monkeypatch.setattr(calibration, "make_joint_jax_env", environment)
    calls = []

    def rollout(policies, **kwargs):
        assert policies == {"blue": "blue-policy", "red": "red-policy"}
        assert kwargs["env"] == "training-environment"
        assert kwargs["role_arrays"] is None  # Preserve random reset-time roles.
        assert kwargs["deterministic"] is False
        assert kwargs["topology_indices"] == [0] * 4
        calls.append(kwargs["episode_seeds"])
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return [-100 - seed % 10 for seed in kwargs["episode_seeds"]], []

    monkeypatch.setattr(calibration, "_run_jax_matchup_episodes_batched", rollout)

    def validate(path, **kwargs):
        assert kwargs["calibration_topology_bank"] == (topology,)
        return (), (), yaml.safe_load(Path(path).read_text())["baseline"]["expected_return"], "hash"

    monkeypatch.setattr(calibration, "load_reference_manifest", validate)
    args = ("recipe", baseline, [red], 42)
    with pytest.raises(RuntimeError, match="interrupted"):
        calibration.calibrate_reference(*args, batches=3, calibration_seed=30, reference_manifest=output)
    assert not output.exists()
    assert len(json.loads(output.with_suffix(".progress.json").read_text())["batches"]) == 1
    report = calibration.calibrate_reference(*args, batches=3, calibration_seed=30, reference_manifest=output)
    assert calls[1] == calls[2]  # Interrupted batch repeats; completed batch is preserved.
    assert len(calls) == 4
    assert report["summary"]["episodes"] == 12
    values = [value for batch in report["batches"] for value in batch["returns"]]
    assert report["summary"]["expected_return"] == np.mean(values)
    assert yaml.safe_load(output.read_text())["baseline"]["expected_return"] == np.mean(values)
    assert report["simulator_steps_with_padding"] == 3 * 64 * 2
    assert calibration.calibrate_reference(*args, batches=3, calibration_seed=30, reference_manifest=output) == report
    assert len(calls) == 4
    output.with_suffix(".calibration.json").write_text(json.dumps({**report, "contract": {"different": True}}))
    with pytest.raises(ValueError, match="Existing calibration differs"):
        calibration.calibrate_reference(*args, batches=3, calibration_seed=30, reference_manifest=output)


def test_calibration_cli_passes_manifest_override(tmp_path, monkeypatch):
    import sys

    from scripts.train import calibrate_alignment_reference as command

    path = str(tmp_path / "seed{seed}.yaml")
    calls = []
    monkeypatch.setattr(command, "calibrate_reference", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "calibrate_alignment_reference",
            "--recipe",
            "cotraining_lstm_alignment_constraint_adaptive_c",
            "--baseline",
            "blue.safetensors",
            "--reference-red",
            "red.safetensors",
            "--training-seed",
            "100",
            "--reference-manifest",
            path,
            "--dry-run",
        ],
    )
    command.main()
    assert calls[0][0][-1] == 100
    assert calls[0][1]["reference_manifest"] == path
    assert calls[0][1]["dry_run"] is True
