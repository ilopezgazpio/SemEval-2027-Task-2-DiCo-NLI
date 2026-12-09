"""Tests for the prediction CSV contract."""

import pandas as pd
import pytest

from models.train_deberta import write_predictions


def test_predictions_have_exactly_two_columns_and_unique_ids(tmp_path):
    path = tmp_path / "dev_predictions.csv"
    write_predictions(
        path,
        ["id_1", "id_2", "id_3"],
        ["EQUIVALENCE", "FORWARD_ENTAILMENT", "NEGATIVE_OTHER"],
    )

    frame = pd.read_csv(path, dtype=str)
    assert list(frame.columns) == ["instance_id", "label"]
    assert frame["instance_id"].is_unique
    assert len(frame) == 3


def test_duplicate_instance_ids_are_rejected(tmp_path):
    path = tmp_path / "dev_predictions.csv"
    with pytest.raises(AssertionError):
        write_predictions(
            path,
            ["id_1", "id_1"],
            ["EQUIVALENCE", "EQUIVALENCE"],
        )
