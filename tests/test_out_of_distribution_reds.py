import json
import math
from dataclasses import replace
from unittest.mock import Mock

import pytest
from CybORG.Agents import DiscoveryFSRed, FiniteStateRedAgent, RandomSelectRedAgent
from CybORG.Simulator.Actions import Sleep

from jaxborg._vendor.multi_adversary_cage4 import COMMIT
from jaxborg._vendor.multi_adversary_cage4.FSMultipleSwitchAgent1 import FSMultipleSwitchAgent1
from jaxborg.evaluation import out_of_distribution_reds as ood
from jaxborg.evaluation import scripted_red
from jaxborg.evaluation.cyborg_red_dispatch import cyborg_red_class
from jaxborg.scenarios.cc4.game_variants import CIA_RESILIENCE

FIXED_REDS = (
    "combined",
    "degrader",
    "failure_tracker",
    "impacter",
    "target_a",
    "target_a_operational",
    "target_a_restricted",
    "target_b",
    "target_b_operational",
    "target_b_restricted",
)


def test_native_registry_uses_released_classes_and_keeps_training_settings_separate():
    assert ood.RELEASED_REDS == ("discovery", "random", *FIXED_REDS, "switching_four_phase")
    assert cyborg_red_class("discovery") is DiscoveryFSRed
    assert cyborg_red_class("random") is RandomSelectRedAgent
    assert cyborg_red_class("switching_four_phase") is FSMultipleSwitchAgent1
    for red in FIXED_REDS:
        cls = cyborg_red_class(red)
        name = "FSRedAgent" + red.title().replace("_", "")
        assert cls.__name__ == name
        assert cls.__module__ == f"jaxborg._vendor.multi_adversary_cage4.{name}"
    with pytest.raises(ValueError, match="unsupported agents"):
        scripted_red.ScriptedRedEvalSettings(reds=("combined",))


def test_default_sweep_runs_all_reds_on_a_real_blue_bundle(tmp_path, monkeypatch):
    import jax

    from jaxborg.actions.encoding import BLUE_ALLOW_TRAFFIC_END
    from jaxborg.blue_observation_contract import blue_obs_size
    from jaxborg.checkpoint import PolicyBundleEntry, save_jax_bundle, write_sidecar
    from jaxborg.policies import init_policy_params, policy_from_arch

    monkeypatch.delenv("JAXBORG_EVAL_NAME", raising=False)
    attach = Mock()
    monkeypatch.setattr(scripted_red, "attach_results_to_mlflow", attach)
    model = tmp_path / "model_test.safetensors"
    arch = dict(name="recurrent", cell="lstm", hidden_dim=8, hidden_layers=1)
    recipe = {"cage4_enhanced_obs": True, "arch": arch, "train": {"variant": "cia_resilience", "teams": "both"}}
    write_sidecar(tmp_path / "recipe_test.yaml", recipe, seed=4, backend="jax", total_steps=123, train_run_id="run-1")
    policy = policy_from_arch(arch, action_dim=BLUE_ALLOW_TRAFFIC_END)
    obs = blue_obs_size(True)
    params = init_policy_params(policy, jax.random.PRNGKey(0), obs)
    save_jax_bundle(model, {"blue": PolicyBundleEntry(params, "blue", obs, BLUE_ALLOW_TRAFFIC_END, arch)})

    output = tmp_path / "eval" / "ood.jsonl"
    ood.main(["--model", str(model), "--seeds", "10", "--episode-length", "4", "--output", str(output), "--no-mlflow"])
    attach.assert_not_called()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [row["eval_red"] for row in rows] == [*ood.RELEASED_REDS, "switching_impacter", "switching_intermittent"]
    for row in rows:
        assert row["suite"] == "out_of_distribution_reds"
        assert row["eval_name"] == "out-of-distribution-reds"
        assert row["eval_env"] == "cyborg" and row["trained_backend"] == "jax"
        assert row["red_class"] == cyborg_red_class(row["eval_red"]).__name__
        assert row["train_run_id"] == "run-1" and row["train_total_steps"] == 123
        assert row["variant"] == "cia_resilience" and row["resilience_roles"]
        assert row["op_zone_servers"] == 3 and row["cage4_enhanced_obs"]
        assert row["episode_length"] == 4 and row["per_episode_seeds"] == [10]
        assert math.isfinite(row["mean_reward"]) and row["per_episode"] == [row["mean_reward"]]
    assert all(row["red_source"] == "cyborg" for row in rows[:2])
    assert all(row["multi_adversary_commit"] == COMMIT for row in rows[2:13])
    assert all(row["red_source"] == "multi_adversary_cage4" for row in rows[2:13])
    assert all(row["red_source"] == "paper_schedule" for row in rows[13:])


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (["--released-only"], ood.RELEASED_REDS),
        (
            ["--reds", "DiscoveryFSRed", "RandomSelectRedAgent", "FSRedAgentTargetA", "fsm", "sleep"],
            ("discovery", "random", "target_a", "fsm", "sleep"),
        ),
    ],
)
def test_cli_selects_opponents_and_pairs_seeds(tmp_path, monkeypatch, flags, expected):
    from jaxborg.evaluation.episode_seeds import expand_episode_seeds

    model = tmp_path / "model_torch.pt"
    model.touch()
    monkeypatch.setattr(scripted_red, "_load_trained_blue_contract", lambda *args: ({"run": {"train_run_id": "r"}}, {}))
    calls = []

    def fake_cell(backend, path, **kw):
        assert backend == "cyborg" and path == model
        assert kw["deterministic"] and kw["workers"] == 3
        calls.append(kw["variant"].red_agent)
        seeds = expand_episode_seeds(kw["seeds"], kw["episodes_per_seed"])
        return [-1.5] * len(seeds), seeds

    monkeypatch.setattr(scripted_red, "_evaluate_cell", fake_cell)
    attach = Mock()
    monkeypatch.setattr("jaxborg.mlflow_setup.attach_eval_metrics", attach)
    output = tmp_path / "results.jsonl"
    ood.main(
        [
            "--model",
            str(model),
            "--seeds",
            "20-21",
            "--episodes-per-seed",
            "2",
            "--workers",
            "3",
            "--deterministic",
            "--name",
            "ood-check",
            "--output",
            str(output),
            *flags,
        ]
    )
    assert tuple(calls) == expected
    assert all(json.loads(line)["per_episode_seeds"] == [40, 41, 42, 43] for line in output.read_text().splitlines())
    run_id, metrics = attach.call_args.args
    assert run_id == "r"
    for red in expected:
        assert metrics[f"eval.after_training.ood-check.scripted_red.{red}.blue.mean_reward"] == -1.5


def test_schedule_adapters_use_original_selectors_at_boundaries(monkeypatch):
    choose_fsm = Mock(return_value=(None, "fsm"))
    choose_impacter = Mock(return_value=(None, "impacter"))
    monkeypatch.setattr(FiniteStateRedAgent, "_choose_host_and_action", choose_fsm)
    monkeypatch.setattr(FSMultipleSwitchAgent1, "_choose_host_and_action_Impacter", choose_impacter)
    impacter = cyborg_red_class("switching_impacter")()
    for step, expected in [(0, "impacter"), (199, "impacter"), (200, "fsm"), (399, "fsm"), (400, "impacter")]:
        impacter.step = step
        assert impacter._choose_host_and_action({}, [])[1] == expected
    intermittent = cyborg_red_class("switching_intermittent")()
    for step in (0, 4, 5, 9, 10):
        intermittent.step = step
        action = intermittent._choose_host_and_action({}, [])[1]
        if 5 <= step < 10:
            assert isinstance(action, Sleep)
        else:
            assert action == "fsm"


def test_invalid_selection_and_mask_fail_before_rollout():
    with pytest.raises(ValueError, match="duplicates"):
        ood.evaluate_out_of_distribution_reds("unused.pt", reds=["random", "RandomSelectRedAgent"])
    with pytest.raises(ValueError, match="episode_length"):
        ood.OutOfDistributionSettings(episode_length=0)
    with pytest.raises(ValueError, match="action mask"):
        ood.OutOfDistributionSettings().variant_for(replace(CIA_RESILIENCE, blue_block_policy="mission_safe"), "random")
    with pytest.raises(SystemExit):
        ood.main(["--model", "unused.pt", "--released-only", "--reds", "discovery"])
