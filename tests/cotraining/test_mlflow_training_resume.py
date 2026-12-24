"""Check training run identity against an isolated MLflow store."""

import mlflow
import pytest

from jaxborg.training_resume import LATEST_CHECKPOINT, save_training_checkpoint, select_training_resume
from scripts.train.algorithms.ippo_jax import _start_training_run


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    original_uri = mlflow.get_tracking_uri()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JAXBORG_EXP_DIR", str(tmp_path))
    monkeypatch.setenv("JAXBORG_RESUME_MLFLOW_RUN", "1")
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    recipe = {"meta": {"name": "paired"}, "algorithm": "mappo", "train": {"total_timesteps": 100}}
    try:
        run_id = _start_training_run(recipe, 42, None)
        mlflow.log_metric("score", 1, step=20)
        mlflow.end_run()
        save_training_checkpoint(
            tmp_path / LATEST_CHECKPOINT,
            recipe=recipe,
            seed=42,
            completed_updates=2,
            rollout_steps=10,
            state={},
            train_run_id=run_id,
        )
        yield recipe, select_training_resume(tmp_path, recipe, 42, 10, 10, "latest")
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(original_uri)


def test_opt_in_resume_keeps_checkpoint_identity_and_prior_metrics(checkpoint):
    recipe, resume = checkpoint
    run_id = _start_training_run(recipe, 42, resume)
    assert run_id == resume.train_run_id
    run = mlflow.get_run(run_id)
    assert run.data.metrics["score"] == 1
    assert run.data.tags["resume.completed_updates"] == "2"
    assert "resume.parent_run_id" not in run.data.tags


def test_default_resume_starts_new_run_with_parent(checkpoint, monkeypatch):
    recipe, resume = checkpoint
    monkeypatch.delenv("JAXBORG_RESUME_MLFLOW_RUN")
    run_id = _start_training_run(recipe, 42, resume)
    assert run_id != resume.train_run_id
    assert mlflow.get_run(run_id).data.tags["resume.parent_run_id"] == resume.train_run_id


def test_opt_in_without_saved_run_id_starts_fresh(checkpoint):
    recipe, resume = checkpoint
    previous = resume.train_run_id
    resume.train_run_id = None
    run_id = _start_training_run(recipe, 42, resume)
    assert run_id != previous
    assert "resume.parent_run_id" not in mlflow.get_run(run_id).data.tags


def test_opt_in_resume_rejects_mismatched_run_before_reopening(checkpoint):
    recipe, resume = checkpoint
    with pytest.raises(ValueError, match="seed=100"):
        _start_training_run(recipe, 100, resume)
    assert mlflow.active_run() is None
    assert mlflow.get_run(resume.train_run_id).info.status == "FINISHED"
