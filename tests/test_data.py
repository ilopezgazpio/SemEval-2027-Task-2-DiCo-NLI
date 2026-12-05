"""Tests for common.data."""

import pandas as pd
import pytest

from common.data import LABELS, REVERSE, load_split


def test_track1_dev_reference_row_count():
    df = load_split(track=1, split="dev", kind="reference")
    assert len(df) == 660
    assert list(df.columns) == ["instance_id", "text1", "text2", "label", "reverse_pair_id"]


def test_reversal_reciprocity():
    df = load_split(track=1, split="dev", kind="reference")
    by_id = df.set_index("instance_id").to_dict("index")

    for _, row in df.iterrows():
        iid = row["instance_id"]
        rid = row["reverse_pair_id"].strip()
        lbl = row["label"].strip()
        assert lbl in LABELS

        if lbl == "NEGATIVE_OTHER":
            assert rid == ""
        elif rid != "":
            assert rid in by_id
            assert by_id[rid]["reverse_pair_id"].strip() == iid
            assert by_id[rid]["label"].strip() == REVERSE[lbl]


def test_load_split_raises_on_missing_column(tmp_path):
    dev_dir = tmp_path / "dev"
    dev_dir.mkdir(parents=True)
    bad_csv = dev_dir / "dico_nli_dev_track1_reference.csv"
    pd.DataFrame({"instance_id": ["1"], "text1": ["a"], "text2": ["b"]}).to_csv(
        bad_csv, index=False
    )

    with pytest.raises(ValueError, match="Missing required column"):
        load_split(track=1, split="dev", kind="reference", data_dir=tmp_path)

