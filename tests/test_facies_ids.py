"""Regression: score blind core LithCode against decoded facies IDs."""

from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

from facies_clf.config import load_config
from facies_clf.predict import decode_facies_ids, predict_validation
from facies_clf.seg_data import load_core_facies_labels
from facies_clf.train import train_and_evaluate


def test_decode_maps_encoder_index_back_to_contest_id():
    encoder = LabelEncoder().fit(np.arange(1, 10))
    assert int(encoder.transform([1])[0]) == 0
    decoded = decode_facies_ids(np.array([0, 1, 8]), encoder)
    assert list(decoded) == [1, 2, 9]


def test_blind_score_uses_decoded_ids_not_encoder_indexes(tmp_path: Path):
    """The old path compared LabelEncoder indexes (0–8) with LithCode (1–9)."""
    config = load_config()
    config["model"] = {**config.get("model", {}), "n_estimators": 50}
    config["output"] = {**config.get("output", {}), "root": str(tmp_path / "outputs")}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))

    train_and_evaluate(config_path)
    predictions = predict_validation(config_path)

    predicted = predictions["Predicted_Facies"].astype(int)
    assert predicted.min() >= 1
    assert predicted.max() <= 9

    core = load_core_facies_labels(config)
    merged = predictions.merge(
        core[["Well Name", "Depth", "Facies"]],
        on=["Well Name", "Depth"],
        how="inner",
    )
    merged = merged.loc[merged["Facies"].between(1, 9)]
    assert len(merged) == 800

    y_true = merged["Facies"].astype(int)
    y_decoded = merged["Predicted_Facies"].astype(int)
    y_encoded = y_decoded - 1
    decoded_accuracy = accuracy_score(y_true, y_decoded)
    encoded_accuracy = accuracy_score(y_true, y_encoded)
    assert decoded_accuracy > 0.40
    assert decoded_accuracy > encoded_accuracy + 0.25
