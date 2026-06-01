"""Tests for SEG contest data loading."""

from facies_clf.config import load_config
from facies_clf.seg_data import (
    ensure_seg_data,
    load_training_data,
    load_validation_data,
    train_test_split_by_well,
)


def test_seg_training_data_loaded():
    config = load_config()
    ensure_seg_data(config)
    df = load_training_data(config)
    assert len(df) > 3000
    assert "Facies" in df.columns


def test_validation_has_no_facies_column():
    config = load_config()
    df = load_validation_data(config)
    assert "Facies" not in df.columns
    assert "CRAWFORD" in df["Well Name"].values


def test_well_holdout_split():
    config = load_config()
    df = load_training_data(config)
    train, test = train_test_split_by_well(df, ["SHRIMPLIN", "LUKE G U"])
    assert "SHRIMPLIN" not in train["Well Name"].values
    assert len(train) + len(test) == len(df)
