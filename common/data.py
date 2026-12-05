"""Shared data loader and label constants for SemEval-2027 DiCo-NLI."""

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

REQUIRED_COLUMNS = ["instance_id", "text1", "text2", "label"]
OUTPUT_COLUMNS = ["instance_id", "text1", "text2", "label", "reverse_pair_id"]


def load_split(
    track: Union[int, str],
    split: str,
    kind: str = "reference",
    data_dir: Union[str, Path] = "final_data",
) -> pd.DataFrame:
    """Load a DiCo-NLI split for a given track and kind.

    Args:
        track: Track number (1, 2, 3, or 4).
        split: Dataset split, either "train" or "dev".
        kind: File kind, either "reference" or "labeled".
        data_dir: Base directory containing train/ and dev/ subdirectories.

    Returns:
        DataFrame with columns: instance_id, text1, text2, label, reverse_pair_id.
    """
    if split not in ("train", "dev"):
        raise ValueError(f"Invalid split {split!r}; expected 'train' or 'dev'.")
    if kind == "reference":
        suffix = "reference"
    elif kind == "labeled":
        suffix = "participant_labeled"
    else:
        raise ValueError(f"Invalid kind {kind!r}; expected 'reference' or 'labeled'.")

    path = Path(data_dir) / split / f"dico_nli_{split}_track{track}_{suffix}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s) {missing} in {path}")

    if "reverse_pair_id" not in df.columns:
        df["reverse_pair_id"] = ""

    return df[OUTPUT_COLUMNS].copy()

