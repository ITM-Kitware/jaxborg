import json

import yaml

from jaxborg import mlflow_setup, recipe
from jaxborg.evaluation import jax_scripted_red
from scripts.eval.eval_missing_hmarl_checkpoints import main


def test_backfill_preserves_saved_settings_and_existing_metrics(tmp_path, monkeypatch):
    saved = recipe.load("blue_mappo_unaligned_pbt_5050")
    saved["run"] = {"train_run_id": "blue-run", "total_steps": 69_984_000}
    directory = tmp_path / "mappo_jax" / "blue"
    directory.mkdir(parents=True)
    model = directory / "model_blue.safetensors"
    model.touch()
    sidecar = directory / "recipe_blue.yaml"
    sidecar.write_text(yaml.safe_dump(saved))
    for step in range(10_032_000, 69_984_000, 10_032_000):
        (directory / f"checkpoint_{step}.safetensors").touch()
        (directory / f"recipe_checkpoint_{step}.yaml").write_text(
            yaml.safe_dump({"run": {**saved["run"], "total_steps": step}})
        )
    monkeypatch.setenv("JAXBORG_EXP_DIR", str(tmp_path))
    monkeypatch.setattr(recipe, "project_eval", lambda *a, **kw: {"TOPOLOGY_BANK": ["map"]})
    attached = []

    def evaluate(path, *, reds, seeds, **kwargs):
        assert reds == ["aggressive", "stealthy", "impact"]
        assert seeds == list(range(1000, 1010))
        return [
            {"train_run_id": "blue-run", "eval_red": red, "mean_reward": 1, "std_reward": 0, "n_episodes": 100}
            for red in reds
        ]

    monkeypatch.setattr(jax_scripted_red, "evaluate_jax_scripted_reds", evaluate)
    monkeypatch.setattr(
        mlflow_setup, "attach_eval_metrics", lambda run, metrics, step: attached.append((step, metrics))
    )
    args = ["--model", str(model)]
    main(args)
    main(args)
    (output,) = (tmp_path / "eval").glob("blue_checkpoint_hmarl_reds_*.jsonl")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 21
    assert [step for step, _ in attached] == [*range(10_032_000, 69_984_000, 10_032_000), 69_984_000]
    for _, metrics in attached:
        assert "eval.checkpoint_scripted_reds.aggressive.blue.mean_reward" in metrics
        assert not any(k.startswith("eval.checkpoint_scripted_reds.blue.") for k in metrics)
    assert yaml.safe_load(sidecar.read_text()) == saved

    # A fully configured run needs no supplemental sweep, even with a new run ID.
    saved["eval"]["checkpoint_scripted_reds"]["reds"].extend(["aggressive", "stealthy", "impact"])
    saved["run"]["train_run_id"] = "another-run"
    sidecar.write_text(yaml.safe_dump(saved))
    main(args)
    assert len(attached) == 7
