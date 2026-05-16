"""LAS / CSV well log loading and overview plots."""

from pathlib import Path

import lasio
import numpy as np
import pandas as pd

from facies_clf.config import PROJECT_ROOT, load_config, resolve_path, section
from facies_clf.plotting import save_log_overview
from facies_clf.seg_data import ensure_seg_data, load_training_data


def read_las(path: str | Path) -> pd.DataFrame:
    return lasio.read(str(path)).df()


def load_well_log_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(index=0, errors="ignore")
    if "DEPT" in df.columns:
        df = df.rename(columns={"DEPT": "Depth"})
    return df


def add_ild_log_feature(df: pd.DataFrame, rild_column: str = "RILD") -> pd.DataFrame:
    out = df.copy()
    out["ILD_log0"] = np.log(out[rild_column].astype(float))
    return out


def _normalize_las_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.name == "DEPT":
        return df.reset_index().rename(columns={"DEPT": "Depth"})
    if "DEPT" in df.columns:
        return df.rename(columns={"DEPT": "Depth"})
    return df


def main(config_path: Path | None = None) -> None:
    config = load_config(config_path)
    data = section(config, "data")

    seed = data.get("seed")
    if seed is not None:
        np.random.seed(seed)

    las_glob = data.get("las_glob", "*.las")
    las_file = data.get("las_file", "1050383876.las")
    rild_column = data.get("rild_column", "RILD")
    gamma_step = data.get("gamma_step", 0.1)

    if data.get("source") == "seg":
        ensure_seg_data(config)
        demo_well = data.get("demo_well", "SHRIMPLIN")
        df = load_training_data(config)
        df = df[df["Well Name"] == demo_well].copy()
        print(f"SEG training well: {demo_well} ({len(df)} rows)")
    elif las_files := sorted(PROJECT_ROOT.glob(las_glob)):
        from welly import Project

        project = Project.from_las(str(PROJECT_ROOT / las_glob))
        print(project)
        keys = ["Gamma"]
        project.data_as_matrix(X_keys=keys, step=gamma_step, alias={"Gamma": ["GR"]})
        las_path = resolve_path(las_file)
        if not las_path.exists():
            las_path = las_files[0]
        df = read_las(las_path)
    else:
        print("No LAS files found; use data.source: seg or add LAS files to project root.")
        return

    df = _normalize_las_dataframe(df)
    if rild_column in df.columns:
        df = add_ild_log_feature(df, rild_column=rild_column)

    print(f"Loaded {len(df)} rows, columns: {list(df.columns)}")
    print(df.describe())

    overview = save_log_overview(df, config)
    if overview:
        print(f"Saved figure: {overview}")


if __name__ == "__main__":
    main()
