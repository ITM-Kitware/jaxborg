import pytest

from plots.plot_mlflow import load_figure_file, resolve_tracking_uri


def test_figure_recipe_preserves_metric_patterns_and_export_options(tmp_path):
    recipe = tmp_path / "figures.yaml"
    recipe.write_text(
        """figures:
  - name: returns
    metrics:
      - key: team.*.return
        panel: Return
  - name: loss
    panels: [loss_value]
smoothing: 3
formats: [pdf]
"""
    )

    figures, options = load_figure_file(recipe)

    assert [figure.name for figure in figures] == ["returns", "loss"]
    assert [(panel.pattern, panel.title) for panel in figures[0].panels] == [("team.*.return", "Return")]
    assert figures[1].panels[0].pattern == "loss_value"
    assert options == {"smoothing": 3, "formats": ["pdf"]}


def test_tracking_uri_uses_existing_store_unless_overridden(tmp_path, monkeypatch):
    monkeypatch.setenv("JAXBORG_EXP_DIR", str(tmp_path))
    database = tmp_path / "mlflow.db"
    database.touch()

    assert resolve_tracking_uri(None, remote=False) == f"sqlite:///{database}"
    assert resolve_tracking_uri("http://localhost:5000", remote=False) == "http://localhost:5000"


def test_missing_store_reports_configuration_without_creating_database(tmp_path, monkeypatch):
    monkeypatch.setenv("JAXBORG_EXP_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError, match="JAXBORG_EXP_DIR"):
        resolve_tracking_uri(None, remote=False)
    assert not (tmp_path / "mlflow.db").exists()
