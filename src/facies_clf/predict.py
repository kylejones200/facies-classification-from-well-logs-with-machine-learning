"""Apply a trained facies model to SEG validation wells."""

import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

from facies_clf.config import (
    load_config,
    model_output_path,
    predictions_output_path,
    section,
)
from facies_clf.plotting import compare_facies_plot
from facies_clf.seg_data import (
    DEPTH_COLUMN,
    FACIES_COLORS,
    WELL_COLUMN,
    ensure_seg_data,
    facies_name_map,
    load_core_facies_labels,
    load_validation_data,
)

logger = logging.getLogger(__name__)


def decode_facies_ids(preds, label_encoder):
    """Map model output back to contest facies IDs.

    Training fits a LabelEncoder, so ``predict`` returns 0–8. The core CSV
    ``LithCode`` column uses the original IDs 1–9. Scoring the encoded indexes
    against that column is the old error (about 12% accuracy).
    """
    if label_encoder is None:
        return preds
    return label_encoder.inverse_transform(preds)


def load_artifact(config: dict) -> dict:
    path = model_output_path(config)
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}; run facies-train first.")
    return joblib.load(path)


def predict_validation(config_path: Path | None = None) -> pd.DataFrame:
    config = load_config(config_path)
    ensure_seg_data(config)
    artifact = load_artifact(config)
    clf = artifact["model"]
    features = artifact["features"]
    df = load_validation_data(config)
    X = df[features].dropna()
    preds = decode_facies_ids(clf.predict(X), artifact.get("label_encoder"))
    out = df.loc[X.index].copy()
    out["Predicted_Facies"] = preds
    names = artifact.get("facies_names") or facies_name_map(config)
    out["Predicted_Label"] = out["Predicted_Facies"].map(lambda f: names.get(int(f), str(f)))
    seg_cfg = section(section(config, "data"), "seg")
    filename = seg_cfg.get("predictions_file", "validation_predictions.csv")
    pred_path = predictions_output_path(config, filename)
    out.to_csv(pred_path, index=False)
    logger.info("Wrote %s rows to %s", len(out), pred_path)
    for well in seg_cfg.get("plot_wells", ["STUART", "CRAWFORD"]):
        if well in out[WELL_COLUMN].values:
            _plot_predicted_well(out, well, config)

    _score_against_core_facies(out, config)
    return out


def _score_against_core_facies(predictions: pd.DataFrame, config: dict) -> None:
    core = load_core_facies_labels(config)
    if core is None:
        logger.info(
            "Core facies file not found; run: uv run facies-fetch-data "
            "(downloads blind_stuart_crawford_core_facies.csv)"
        )
        return

    merged = predictions.merge(
        core[[WELL_COLUMN, DEPTH_COLUMN, "Facies"]],
        on=[WELL_COLUMN, DEPTH_COLUMN],
        how="inner",
    )
    if merged.empty:
        logger.warning("No depth matches between predictions and core facies.")
        return

    valid = merged["Facies"].between(1, 9)
    if (~valid).any():
        logger.info("Excluding %d core rows with Facies outside 1–9.", (~valid).sum())
    merged = merged.loc[valid]
    if merged.empty:
        return

    y_true = merged["Facies"].astype(int)
    y_pred = merged["Predicted_Facies"].astype(int)
    logger.info(
        "Core facies score (%d matched depths): %.1f%% accuracy",
        len(merged),
        100 * accuracy_score(y_true, y_pred),
    )
    names = facies_name_map(config)
    target_names = [names.get(int(c), str(c)) for c in sorted(y_true.unique())]
    logger.info(
        "\n%s",
        classification_report(
            y_true,
            y_pred,
            labels=sorted(y_true.unique()),
            target_names=target_names,
            zero_division=0,
        ),
    )


def _plot_predicted_well(df: pd.DataFrame, well_name: str, config: dict) -> None:
    logs = df[df[WELL_COLUMN] == well_name].copy().sort_values(DEPTH_COLUMN)
    logs["Facies"] = logs["Predicted_Facies"]
    logs["Prediction"] = logs["Predicted_Facies"]
    compare_facies_plot(
        logs,
        "Prediction",
        FACIES_COLORS,
        config=config,
        figure_stem=f"well_{well_name.lower().replace(' ', '_')}_predicted",
    )
    logger.info("Well log plot for %s", well_name)


def main(config_path: Path | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    predict_validation(config_path)


if __name__ == "__main__":
    main()
