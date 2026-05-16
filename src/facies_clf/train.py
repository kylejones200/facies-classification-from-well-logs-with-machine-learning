"""Train a Random Forest facies classifier."""

import logging
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from facies_clf.config import (
    figure_output_path,
    load_config,
    model_output_path,
    section,
)
from facies_clf.seg_data import (
    DEFAULT_FEATURES,
    WELL_COLUMN,
    ensure_seg_data,
    facies_name_map,
    load_training_data,
    train_test_split_by_well,
)
from facies_clf.synthetic_data import make_synthetic_facies_df

logger = logging.getLogger(__name__)


def load_training_frame(config: dict) -> pd.DataFrame:
    data_cfg = section(config, "data")
    if data_cfg.get("source", "seg") == "seg":
        return load_training_data(config)
    seed = data_cfg.get("seed", 42)
    n_samples = data_cfg.get("n_samples", 2000)
    return make_synthetic_facies_df(n_samples=n_samples, seed=seed)


def _resolve_label_column(df: pd.DataFrame, config: dict) -> str:
    label_column = section(config, "model").get("label_column", "Facies")
    if label_column not in df.columns and "Facies" in df.columns:
        return "Facies"
    return label_column


def _split_train_test(
    df: pd.DataFrame, config: dict, label_column: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    model_cfg = section(config, "model")
    data_cfg = section(config, "data")
    seed = data_cfg.get("seed", 42)
    features = model_cfg.get("features", DEFAULT_FEATURES)

    if model_cfg.get("split_strategy", "well_holdout") == "well_holdout":
        test_wells = model_cfg.get("test_wells", ["CRAWFORD", "STUART"])
        train_df, test_df = train_test_split_by_well(df, test_wells)
        if test_df.empty:
            wells = sorted(df[WELL_COLUMN].unique())
            n_holdout = max(1, int(len(wells) * model_cfg.get("test_well_fraction", 0.25)))
            holdout = wells[-n_holdout:]
            logger.warning(
                "Test wells %s not in training file; holding out %s instead.",
                test_wells,
                holdout,
            )
            train_df, test_df = train_test_split_by_well(df, holdout)
        return (
            train_df[features],
            test_df[features],
            train_df[label_column],
            test_df[label_column],
        )

    X = df[features]
    y = df[label_column]
    test_size = model_cfg.get("test_size", 0.2)
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def train_and_evaluate(config_path: Path | None = None) -> Path:
    config = load_config(config_path)
    data_cfg = section(config, "data")
    model_cfg = section(config, "model")
    output_cfg = section(config, "output")

    if data_cfg.get("source", "seg") == "seg":
        ensure_seg_data(config)

    seed = data_cfg.get("seed", 42)
    features = model_cfg.get("features", DEFAULT_FEATURES)
    df = load_training_frame(config)
    label_column = _resolve_label_column(df, config)

    X_train, X_test, y_train, y_test = _split_train_test(df, config, label_column)

    le = LabelEncoder()
    le.fit(df[label_column].astype(int) if label_column == "Facies" else df[label_column])
    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)

    clf = RandomForestClassifier(
        n_estimators=model_cfg.get("n_estimators", 200),
        max_depth=model_cfg.get("max_depth", 15),
        random_state=seed,
    )
    clf.fit(X_train, y_train_enc)
    preds = clf.predict(X_test)

    class_names = [str(c) for c in le.classes_]
    if data_cfg.get("source") == "seg":
        names = facies_name_map(config)
        class_names = [names.get(int(c), str(c)) for c in le.classes_]

    logger.info("\n%s", classification_report(y_test_enc, preds, target_names=class_names))
    for feat, imp in sorted(zip(features, clf.feature_importances_), key=lambda item: -item[1]):
        logger.info("  %s: %.3f", feat, imp)

    model_path = model_output_path(config)
    artifact = {
        "model": clf,
        "label_encoder": le,
        "features": features,
        "source": data_cfg.get("source", "seg"),
        "facies_names": facies_name_map(config) if data_cfg.get("source") == "seg" else {},
    }
    joblib.dump(artifact, model_path)
    logger.info("Saved model: %s", model_path)

    dpi = output_cfg.get("figure_dpi", 300)
    _save_confusion_matrix(y_test_enc, preds, class_names, config, dpi)
    _save_qc_crossplot(df, label_column, le, config, model_cfg.get("alpha", 0.4))
    return model_path


def _save_confusion_matrix(y_true, y_pred, class_names: list[str], config: dict, dpi: int) -> Path:
    cm = confusion_matrix(y_true, y_pred)
    save_path = figure_output_path(config, "confusion_matrix")
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", save_path)
    return save_path


def _save_qc_crossplot(
    df: pd.DataFrame, label_column: str, le: LabelEncoder, config: dict, alpha: float
) -> Path:
    model_cfg = section(config, "model")
    x_col = model_cfg.get("qc_x", "PHIND")
    y_col = model_cfg.get("qc_y", "PE")
    if x_col not in df.columns or y_col not in df.columns:
        x_col, y_col = "NPHI", "RHOB"
    save_path = figure_output_path(config, "facies_qc_crossplot")
    fig, ax = plt.subplots(figsize=(7, 7))
    names = section(config, "data").get("source") == "seg" and facies_name_map(config) or {}
    for class_id in le.classes_:
        mask = df[label_column] == class_id
        label = names.get(int(class_id), str(class_id)) if names else str(class_id)
        ax.scatter(df.loc[mask, x_col], df.loc[mask, y_col], s=5, alpha=alpha, label=label)
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    if y_col == "PE":
        ax.invert_yaxis()
    ax.legend(markerscale=3, fontsize=8)
    fig.tight_layout()
    dpi = section(config, "output").get("figure_dpi", 300)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved figure: %s", save_path)
    return save_path


def main(config_path: Path | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train_and_evaluate(config_path)


if __name__ == "__main__":
    main()
