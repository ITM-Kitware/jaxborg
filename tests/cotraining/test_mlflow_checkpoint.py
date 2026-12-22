from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from jaxborg import mlflow_setup
from jaxborg.mlflow_setup import (
    CheckpointEvalSettings,
    MlflowCheckpointEvaluator,
    checkpoint_eval_due,
    log_artifact_with_retry,
)


def _recipe(*, teams: str = "both", **checkpoint_eval):
    settings = {
        "every_steps": 100,
        "episodes_per_seed": 7,
        "seed": 123,
        "deterministic": True,
    }
    settings.update(checkpoint_eval)
    return {
        "meta": {"name": "checkpoint-eval-test"},
        "train": {"teams": teams},
        "mlflow": {"checkpoint_eval": settings},
    }


class FakeMlflow:
    def __init__(self):
        self.artifacts = []
        self.metrics = []

    def log_artifact(self, path, *, artifact_path):
        self.artifacts.append((path, artifact_path))

    def log_metrics(self, metrics, *, step):
        self.metrics.append((metrics, step))


@pytest.mark.parametrize(
    ("filename", "destination"), [("model_seed200.safetensors", None), ("training_latest.msgpack", "training")]
)
def test_artifact_retry_survives_temporary_loss_of_group_access(monkeypatch, tmp_path, filename, destination):
    path = tmp_path / filename
    path.write_bytes(b"weights")
    delays = []
    monkeypatch.setattr(mlflow_setup, "sleep", delays.append)

    def copy(source, *, artifact_path):
        if sum(delays) < 20:
            raise PermissionError("group access pending")
        assert Path(source).read_bytes() == b"weights"

    upload = Mock(side_effect=copy)
    monkeypatch.setattr(mlflow_setup.mlflow, "log_artifact", upload)
    log_artifact_with_retry(path, artifact_path=destination)

    assert 20 <= sum(delays) <= 60
    assert upload.call_args_list == [call(str(path), artifact_path=destination)] * (len(delays) + 1)


def test_checkpoint_retries_only_the_failed_copy(monkeypatch):
    delays = []
    monkeypatch.setattr(mlflow_setup, "sleep", delays.append)
    tracker = Mock()
    tracker.log_artifact.side_effect = [None, PermissionError("busy"), None]
    evaluate = Mock(return_value={"blue": 2, "red": -2})
    evaluator = MlflowCheckpointEvaluator(_recipe(), mlflow_module=tracker)
    evaluator.on_checkpoint("model.safetensors", "recipe.yaml", env_steps=100, evaluate_fn=evaluate)

    assert len(delays) == 1
    assert tracker.log_artifact.call_args_list == [
        call("model.safetensors", artifact_path="checkpoints/step-100"),
        call("recipe.yaml", artifact_path="checkpoints/step-100"),
        call("recipe.yaml", artifact_path="checkpoints/step-100"),
    ]
    evaluate.assert_called_once_with(7)
    tracker.log_metrics.assert_called_once()


def test_artifact_retry_propagates_persistent_permission_error(monkeypatch):
    delays = []
    monkeypatch.setattr(mlflow_setup, "sleep", delays.append)
    upload = Mock(side_effect=PermissionError("still denied"))
    monkeypatch.setattr(mlflow_setup.mlflow, "log_artifact", upload)

    with pytest.raises(PermissionError, match="still denied"):
        log_artifact_with_retry("model.safetensors")

    assert sum(delays) == 60
    assert upload.call_count == len(delays) + 1


def test_artifact_retry_propagates_other_errors_immediately(monkeypatch):
    monkeypatch.setattr(mlflow_setup, "sleep", lambda _: pytest.fail("unexpected retry"))
    upload = Mock(side_effect=FileNotFoundError("missing model"))
    monkeypatch.setattr(mlflow_setup.mlflow, "log_artifact", upload)

    with pytest.raises(FileNotFoundError, match="missing model"):
        log_artifact_with_retry("model.safetensors")
    upload.assert_called_once()


def test_checkpoint_eval_settings_default_to_disabled():
    settings = CheckpointEvalSettings.from_recipe({"meta": {"name": "defaults"}, "train": {"teams": "blue"}})

    assert settings.every_steps == 0
    assert settings.episodes_per_seed == 10
    assert settings.seed is None
    assert settings.deterministic is False


def test_checkpoint_eval_settings_read_nested_mlflow_config():
    settings = CheckpointEvalSettings.from_recipe(_recipe())

    assert settings.every_steps == 100
    assert settings.episodes_per_seed == 7
    assert settings.seed == 123
    assert settings.deterministic is True


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"every_steps": True}, "every_steps"),
        ({"every_steps": -1}, "every_steps"),
        ({"episodes_per_seed": True}, "episodes_per_seed"),
        ({"episodes_per_seed": 0}, "episodes_per_seed"),
        ({"seed": True}, "seed"),
        ({"seed": -1}, "seed"),
        ({"deterministic": 1}, "deterministic"),
    ],
)
def test_checkpoint_eval_settings_validate_values(override, message):
    with pytest.raises(ValueError, match=message):
        CheckpointEvalSettings.from_recipe(_recipe(**override))


@pytest.mark.parametrize(
    "recipe",
    [
        {"train": {"teams": "blue"}, "mlflow": []},
        {"train": {"teams": "blue"}, "mlflow": {"checkpoint_eval": []}},
    ],
)
def test_checkpoint_eval_settings_reject_non_mapping_sections(recipe):
    with pytest.raises(ValueError, match="must be a mapping"):
        CheckpointEvalSettings.from_recipe(recipe)


def test_checkpoint_eval_settings_accept_legacy_episodes_key():
    recipe = _recipe()
    recipe["mlflow"]["checkpoint_eval"].pop("episodes_per_seed")
    recipe["mlflow"]["checkpoint_eval"]["episodes"] = 4

    settings = CheckpointEvalSettings.from_recipe(recipe)

    assert settings.episodes_per_seed == 4
    assert settings.episodes == 4


def test_checkpoint_eval_settings_reject_both_episode_count_names():
    recipe = _recipe()
    recipe["mlflow"]["checkpoint_eval"]["episodes"] = 4

    with pytest.raises(ValueError, match="not both"):
        CheckpointEvalSettings.from_recipe(recipe)


def test_checkpoint_eval_due_when_step_boundary_is_crossed():
    assert not checkpoint_eval_due(0, 99, 100)
    assert checkpoint_eval_due(99, 100, 100)
    assert not checkpoint_eval_due(100, 199, 100)
    assert checkpoint_eval_due(199, 250, 100)
    assert checkpoint_eval_due(0, 350, 100)


def test_checkpoint_eval_due_on_final_update_without_crossing_boundary():
    assert checkpoint_eval_due(100, 150, 100, final=True)
    assert not checkpoint_eval_due(100, 150, 0, final=True)
    assert not checkpoint_eval_due(0, 100, 0)


@pytest.mark.parametrize(
    "args",
    [
        (-1, 0, 100),
        (100, 99, 100),
        (0, 100, -1),
        (True, 100, 100),
        (0, 100, True),
    ],
)
def test_checkpoint_eval_due_validates_inputs(args):
    with pytest.raises(ValueError):
        checkpoint_eval_due(*args)


def test_disabled_evaluator_is_a_noop():
    fake_mlflow = FakeMlflow()
    evaluator = MlflowCheckpointEvaluator(
        {"meta": {"name": "disabled"}, "train": {"teams": "blue"}},
        mlflow_module=fake_mlflow,
    )

    assert not evaluator.enabled
    assert not evaluator.due(0, 100, final=True)
    assert (
        evaluator.on_checkpoint(
            "unused.safetensors",
            "unused.yaml",
            env_steps=100,
            evaluate_fn=lambda _: pytest.fail("disabled evaluator ran evaluation"),
        )
        == {}
    )
    assert fake_mlflow.artifacts == []
    assert fake_mlflow.metrics == []


def test_evaluator_due_uses_configured_step_interval():
    evaluator = MlflowCheckpointEvaluator(_recipe(every_steps=250), mlflow_module=FakeMlflow())

    assert evaluator.enabled
    assert not evaluator.due(0, 249)
    assert evaluator.due(249, 250)
    assert evaluator.due(250, 300, final=True)


def test_checkpoint_is_artifacted_evaluated_and_logged_for_both_teams(tmp_path):
    fake_mlflow = FakeMlflow()
    evaluator = MlflowCheckpointEvaluator(_recipe(), mlflow_module=fake_mlflow)
    checkpoint = tmp_path / "checkpoint_120.safetensors"
    sidecar = tmp_path / "recipe_checkpoint_120.yaml"
    checkpoint.write_bytes(b"model")
    sidecar.write_text("meta:\n  name: test\n")
    calls = []

    def evaluate(episodes):
        calls.append(episodes)
        return {"blue": -20.0, "red": 20}

    means = evaluator.on_checkpoint(
        checkpoint,
        sidecar,
        env_steps=120,
        evaluate_fn=evaluate,
    )

    assert calls == [7]
    assert means == {"blue": -20.0, "red": 20.0}
    assert fake_mlflow.artifacts == [
        (str(checkpoint), "checkpoints/step-120"),
        (str(sidecar), "checkpoints/step-120"),
    ]
    assert fake_mlflow.metrics == [
        (
            {
                "eval.checkpoint.blue.mean_reward": -20.0,
                "eval.checkpoint.blue.mean_reward_default": -20.0,
                "eval.checkpoint.red.mean_reward": 20.0,
                "eval.checkpoint.red.mean_reward_default": 20.0,
            },
            120,
        )
    ]


@pytest.mark.parametrize(
    ("teams", "expected"),
    [
        ("blue", {"blue": -4.0}),
        ("red", {"red": 4.0}),
        ("both", {"blue": -4.0, "red": 4.0}),
    ],
)
def test_checkpoint_metrics_include_only_trained_teams(tmp_path, teams, expected):
    fake_mlflow = FakeMlflow()
    evaluator = MlflowCheckpointEvaluator(_recipe(teams=teams), mlflow_module=fake_mlflow)
    checkpoint = tmp_path / f"{teams}.safetensors"
    sidecar = tmp_path / f"{teams}.yaml"
    checkpoint.touch()
    sidecar.touch()

    means = evaluator.on_checkpoint(
        checkpoint,
        sidecar,
        env_steps=200,
        evaluate_fn=lambda _: {"blue": -4.0, "red": 4.0},
    )

    assert means == expected
    expected_metrics = {
        f"eval.checkpoint.{team}.{name}": reward
        for team, reward in expected.items()
        for name in ("mean_reward", "mean_reward_default")
    }
    assert fake_mlflow.metrics == [(expected_metrics, 200)]


def test_checkpoint_paths_accept_pathlike_values(tmp_path):
    fake_mlflow = FakeMlflow()
    evaluator = MlflowCheckpointEvaluator(_recipe(teams="blue"), mlflow_module=fake_mlflow)
    checkpoint: Path = tmp_path / "checkpoint.safetensors"
    sidecar: Path = tmp_path / "recipe.yaml"

    evaluator.on_checkpoint(
        checkpoint,
        sidecar,
        env_steps=1,
        evaluate_fn=lambda _: {"blue": 1.0},
    )

    assert fake_mlflow.artifacts == [
        (str(checkpoint), "checkpoints/step-1"),
        (str(sidecar), "checkpoints/step-1"),
    ]


def test_checkpoint_structured_result_logs_global_cia_at_checkpoint_step(tmp_path):
    fake_mlflow = FakeMlflow()
    evaluator = MlflowCheckpointEvaluator(_recipe(), mlflow_module=fake_mlflow)
    checkpoint = tmp_path / "checkpoint.safetensors"
    sidecar = tmp_path / "recipe.yaml"

    result = evaluator.on_checkpoint(
        checkpoint,
        sidecar,
        env_steps=300,
        evaluate_fn=lambda _: SimpleNamespace(
            mean_rewards={"blue": 2.0, "red": -2.0},
            reward_scores={
                "mean_reward_default": 2.0,
                "std_reward_default": 1.0,
                "mean_reward_shaping": -10.0,
                "std_reward_shaping": 3.0,
            },
            cia_summary={
                "n": 3,
                "c": {"mean": -1.0, "std": 1.5},
                "i": {"mean": -2.0, "std": 2.5},
                "a": {"mean": -3.0, "std": 3.5},
            },
        ),
    )

    assert result == {"blue": 2.0, "red": -2.0}
    assert fake_mlflow.metrics == [
        (
            {
                "eval.checkpoint.blue.mean_reward": 2.0,
                "eval.checkpoint.blue.mean_reward_default": 2.0,
                "eval.checkpoint.blue.std_reward_default": 1.0,
                "eval.checkpoint.blue.mean_reward_shaping": -10.0,
                "eval.checkpoint.blue.std_reward_shaping": 3.0,
                "eval.checkpoint.red.mean_reward": -2.0,
                "eval.checkpoint.red.mean_reward_default": -2.0,
                "eval.checkpoint.cia.c.mean": -1.0,
                "eval.checkpoint.cia.c.std": 1.5,
                "eval.checkpoint.cia.c.mean_minus_std": -2.5,
                "eval.checkpoint.cia.c.mean_plus_std": 0.5,
                "eval.checkpoint.cia.i.mean": -2.0,
                "eval.checkpoint.cia.i.std": 2.5,
                "eval.checkpoint.cia.i.mean_minus_std": -4.5,
                "eval.checkpoint.cia.i.mean_plus_std": 0.5,
                "eval.checkpoint.cia.a.mean": -3.0,
                "eval.checkpoint.cia.a.std": 3.5,
                "eval.checkpoint.cia.a.mean_minus_std": -6.5,
                "eval.checkpoint.cia.a.mean_plus_std": 0.5,
            },
            300,
        )
    ]
