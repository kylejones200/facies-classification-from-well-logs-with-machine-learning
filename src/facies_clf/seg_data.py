"""SEG 2016 ML contest facies dataset — load, fetch, and prepare real well-log data."""

from __future__ import annotations

import logging
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from facies_clf.config import resolve_path, section

logger = logging.getLogger(__name__)

# Official contest repository (October 2016 TLE / SEG ML contest)
SEG_CONTEST_REPO = "https://github.com/seg/2016-ml-contest/tree/master"
GITHUB_BASE = "https://raw.githubusercontent.com/seg/2016-ml-contest/master"

# Local filename → path on seg/2016-ml-contest master branch
SEG_CONTEST_FILES = {
    "training_data.csv": "training_data.csv",
    "validation_nofacies.csv": "validation_data_nofacies.csv",
    "nofacies_data.csv": "nofacies_data.csv",
    "blind_stuart_crawford_core_facies.csv": "blind_stuart_crawford_core_facies.csv",
}
# Files fetched by default (enough to train + predict blind wells)
SEG_FILES = {
    "training_data.csv": "training_data.csv",
    "validation_nofacies.csv": "validation_data_nofacies.csv",
}

FACIES_COLORS = [
    "#F4F400",
    "#F4C800",
    "#F48C14",
    "#F40000",
    "#C80000",
    "#960000",
    "#640000",
    "#963200",
    "#320096",
]

WELL_COLUMN = "Well Name"
DEPTH_COLUMN = "Depth"
DEFAULT_FEATURES = [
    "GR",
    "ILD_log10",
    "DeltaPHI",
    "PHIND",
    "PE",
    "NM_M",
    "RELPOS",
]


def seg_data_dir(config: dict) -> Path:
    """Directory for SEG CSV files (under repo or config override)."""
    data_cfg = section(config, "data")
    seg_cfg = section(data_cfg, "seg")
    rel = seg_cfg.get("data_dir", "data/seg")
    return resolve_path(rel)


def facies_labels_path(config: dict) -> Path:
    return seg_data_dir(config) / "facies_labels.csv"


def load_facies_labels(config: dict) -> pd.DataFrame:
    """Facies id → short name and description."""
    path = facies_labels_path(config)
    if not path.exists():
        raise FileNotFoundError(f"Missing facies labels: {path}")
    return pd.read_csv(path)


def facies_name_map(config: dict) -> dict[int, str]:
    labels = load_facies_labels(config)
    return dict(zip(labels["Facies"], labels["ShortName"]))


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", url)
    try:
        urllib.request.urlretrieve(url, dest)
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download {url}") from exc


def fetch_seg_csvs(config: dict, force: bool = False) -> Path:
    """Download official SEG contest CSVs into data/seg if missing."""
    data_dir = seg_data_dir(config)
    data_dir.mkdir(parents=True, exist_ok=True)
    seg_cfg = section(section(config, "data"), "seg")
    base = seg_cfg.get("github_base", GITHUB_BASE).rstrip("/")

    for local_name, remote_name in SEG_FILES.items():
        dest = data_dir / local_name
        if dest.exists() and not force:
            continue
        download_file(f"{base}/{remote_name}", dest)

    labels = facies_labels_path(config)
    if not labels.exists():
        raise FileNotFoundError(f"Expected bundled facies labels at {labels}; restore from repo.")

    return data_dir


def try_import_from_vault(config: dict) -> bool:
    """
    Copy CSV exports from a local vault checkout if present.

    Torch7 .t7 files in the vault are not read here; use GitHub CSVs or export
    CSV from the contest repo. This only picks up pre-exported CSV paths.
    """
    seg_cfg = section(section(config, "data"), "seg")
    vault_root = seg_cfg.get("vault_root")
    if not vault_root:
        return False

    vault = Path(vault_root).expanduser()
    if not vault.is_dir():
        logger.warning("Vault path not found: %s", vault)
        return False

    data_dir = seg_data_dir(config)
    data_dir.mkdir(parents=True, exist_ok=True)
    copied = False
    vault_csv_map = {
        "training_data.csv": [
            vault / "training_data.csv",
            vault / "gram" / "dat" / "training_data.csv",
        ],
        "validation_nofacies.csv": [
            vault / "validation_data_nofacies.csv",
            vault / "validation_nofacies.csv",
        ],
    }
    for local_name, candidates in vault_csv_map.items():
        for candidate in candidates:
            if candidate.is_file():
                shutil.copy2(candidate, data_dir / local_name)
                logger.info("Copied %s → %s", candidate, data_dir / local_name)
                copied = True
                break
    return copied


def ensure_seg_data(config: dict, force_download: bool = False) -> Path:
    """Ensure SEG CSVs exist: optional vault copy, then GitHub download."""
    data_cfg = section(config, "data")
    if data_cfg.get("source", "seg") != "seg":
        return seg_data_dir(config)

    try_import_from_vault(config)
    training = seg_data_dir(config) / "training_data.csv"
    if not training.exists() or force_download:
        fetch_seg_csvs(config, force=force_download)
    seg_cfg = section(data_cfg, "seg")
    if seg_cfg.get("optional_files"):
        fetch_optional_seg_files(config, force=force_download)
    return seg_data_dir(config)


def load_training_data(config: dict) -> pd.DataFrame:
    """Labeled wells from the SEG contest training set."""
    ensure_seg_data(config)
    path = seg_data_dir(config) / "training_data.csv"
    return pd.read_csv(path)


def load_validation_data(config: dict) -> pd.DataFrame:
    """Blind-test wells (no Facies column) from the contest."""
    ensure_seg_data(config)
    path = seg_data_dir(config) / "validation_nofacies.csv"
    return pd.read_csv(path)


def fetch_optional_seg_files(config: dict, force: bool = False) -> None:
    """Download extra official files (core facies labels, nofacies alias)."""
    data_dir = seg_data_dir(config)
    seg_cfg = section(section(config, "data"), "seg")
    base = seg_cfg.get("github_base", GITHUB_BASE).rstrip("/")
    optional = set(seg_cfg.get("optional_files", [])) | {
        k for k in SEG_CONTEST_FILES if k not in SEG_FILES
    }
    for local_name in optional:
        remote_name = SEG_CONTEST_FILES.get(local_name, local_name)
        dest = data_dir / local_name
        if dest.exists() and not force:
            continue
        download_file(f"{base}/{remote_name}", dest)


def load_core_facies_labels(config: dict) -> pd.DataFrame | None:
    """
    Core-derived facies for STUART & CRAWFORD (contest scoring reference).

    See blind_stuart_crawford_core_facies.csv in the official repo.
    """
    path = seg_data_dir(config) / "blind_stuart_crawford_core_facies.csv"
    if not path.exists():
        return None
    core = pd.read_csv(path)
    core = core.rename(
        columns={
            "WellName": "Well Name",
            "Depth.ft": "Depth",
            "LithCode": "Facies",
        }
    )
    return core


def load_well_data(config: dict, well_name: str) -> pd.DataFrame:
    """Rows for one well from training or validation files."""
    for loader in (load_training_data, load_validation_data):
        try:
            df = loader(config)
        except FileNotFoundError:
            continue
        if WELL_COLUMN in df.columns and well_name in df[WELL_COLUMN].values:
            return df[df[WELL_COLUMN] == well_name].copy()
    raise ValueError(f"Well {well_name!r} not found in SEG data")


def train_test_split_by_well(
    df: pd.DataFrame,
    test_wells: list[str],
    well_column: str = WELL_COLUMN,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out entire wells for evaluation (recommended for log data)."""
    mask = df[well_column].isin(test_wells)
    return df.loc[~mask].copy(), df.loc[mask].copy()


def prepare_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Feature matrix with NaNs dropped for sklearn."""
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Data missing feature columns: {missing}")
    return df[feature_columns].dropna()


def fetch_cli() -> None:
    """Console entry point: download SEG contest CSVs."""
    import argparse

    parser = argparse.ArgumentParser(description="Fetch SEG facies contest data")
    parser.add_argument("--force", action="store_true", help="Re-download CSVs")
    args = parser.parse_args()
    from facies_clf.config import load_config

    config = load_config()
    try_import_from_vault(config)
    fetch_seg_csvs(config, force=args.force)
    fetch_optional_seg_files(config, force=args.force)
    print(f"SEG data ready in {seg_data_dir(config)}")
    print(f"Official repo: {SEG_CONTEST_REPO}")
