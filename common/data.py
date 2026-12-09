"""Track 1 data loading and label constants for SemEval-2027 DiCo-NLI."""

from pathlib import Path
from typing import Union

import pandas as pd

LABELS = [
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
]

REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}

BASE_COLUMNS = ["instance_id", "text1", "text2", "label"]
OUTPUT_COLUMNS = BASE_COLUMNS + ["reverse_pair_id"]


def split_path(
    track: Union[int, str],
    split: str,
    kind: str = "reference",
    data_dir: Union[str, Path] = "final_data",
) -> Path:
    """Return the CSV path for one Track 1 split."""
    if split not in ("train", "dev"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'dev'.")
    if kind == "reference":
        suffix = "reference"
    elif kind == "labeled":
        suffix = "participant_labeled"
    else:
        raise ValueError(f"Invalid kind {kind!r}; expected 'reference' or 'labeled'.")
    return Path(data_dir) / split / f"dico_nli_{split}_track{track}_{suffix}.csv"


def load_csv(path: Union[str, Path], *, require_reverse: bool = False) -> pd.DataFrame:
    """Read a reference CSV and keep only the modelling columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in BASE_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {path}")

    has_reverse = "reverse_pair_id" in df.columns
    if require_reverse:
        if not has_reverse:
            raise ValueError(f"{path} has no reverse_pair_id column.")
        if df["reverse_pair_id"].astype(str).str.strip().eq("").all():
            raise ValueError(f"{path} has an empty reverse_pair_id column.")

    if not has_reverse:
        df["reverse_pair_id"] = ""
    df["reverse_pair_id"] = df["reverse_pair_id"].fillna("").astype(str)

    return df[OUTPUT_COLUMNS].copy()


def load_split(
    track: Union[int, str] = 1,
    split: str = "train",
    kind: str = "reference",
    data_dir: Union[str, Path] = "final_data",
) -> pd.DataFrame:
    """Load a Track 1 train/dev split by track number and split name."""
    return load_csv(split_path(track, split, kind, data_dir))
