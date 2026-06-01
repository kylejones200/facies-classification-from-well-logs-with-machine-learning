"""Tests for configuration and synthetic data helpers."""

import numpy as np
import pandas as pd

from facies_clf.config import PROJECT_ROOT, figure_output_path, load_config, section
from facies_clf.synthetic_data import make_synthetic_facies_df
from facies_clf.well_logs import add_ild_log_feature


def test_load_config_has_expected_sections():
    config = load_config(PROJECT_ROOT / "config.yaml")
    assert section(config, "data")["source"] == "seg"
    assert section(config, "output")["root"] == "outputs"


def test_figure_output_path_under_outputs(tmp_path, monkeypatch):
    config = {
        "output": {
            "root": str(tmp_path / "outputs"),
            "figures_dir": "figures",
            "figure_format": "png",
        }
    }
    path = figure_output_path(config, "test_plot")
    assert path == tmp_path / "outputs" / "figures" / "test_plot.png"


def test_make_synthetic_facies_df():
    df = make_synthetic_facies_df(n_samples=100, seed=0)
    assert len(df) == 100
    assert set(df["facies"]) <= {"Sand", "Shale", "Carbonate"}


def test_add_ild_log_feature():
    df = pd.DataFrame({"RILD": [1.0, np.e, 10.0]})
    out = add_ild_log_feature(df)
    np.testing.assert_allclose(out["ILD_log0"].values, [0.0, 1.0, np.log(10)])
