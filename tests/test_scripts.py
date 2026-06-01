"""Smoke tests for CLI entry points."""

from facies_clf.config import load_config
from facies_clf.plots import main as plots_main
from facies_clf.train import train_and_evaluate


def test_plots_main(tmp_path, monkeypatch):
    config = load_config()
    config["output"] = {
        **config.get("output", {}),
        "root": str(tmp_path / "outputs"),
    }
    config_path = tmp_path / "config.yaml"
    import yaml

    with config_path.open("w") as f:
        yaml.dump(config, f)
    out = plots_main(config_path)
    assert out.exists()


def test_train_facies_writes_model_and_figures(tmp_path, monkeypatch):
    config = load_config()
    config["data"] = {**config.get("data", {}), "source": "synthetic", "n_samples": 200}
    config["model"] = {
        **config.get("model", {}),
        "split_strategy": "random",
        "label_column": "facies",
        "features": ["GR", "NPHI", "RHOB", "RT"],
    }
    config["output"] = {
        **config.get("output", {}),
        "root": str(tmp_path / "outputs"),
    }
    config_path = tmp_path / "config.yaml"
    import yaml

    with config_path.open("w") as f:
        yaml.dump(config, f)
    model_path = train_and_evaluate(config_path)
    assert model_path.exists()
    assert (tmp_path / "outputs" / "figures" / "confusion_matrix.png").exists()
