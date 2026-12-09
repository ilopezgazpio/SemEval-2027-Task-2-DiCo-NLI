"""Append-only experiment log utilities."""

import csv
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_LOG_PATH = REPO_ROOT / "experiments" / "experiment_log.csv"

EXPERIMENT_LOG_COLUMNS = [
    "timestamp",
    "run_name",
    "track",
    "method",
    "backbone",
    "seed",
    "lam",
    "lr",
    "epochs",
    "batch_size",
    "max_length",
    "dev_weighted_f1",
    "dev_soft_cons",
    "dev_hard_cons",
    "dev_macro_f1",
    "dev_accuracy",
    "config_path",
    "predictions_path",
]


def append_experiment_row(row: Mapping[str, Any]) -> None:
    """Append one row to experiments/experiment_log.csv."""
    EXPERIMENT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = (
        not EXPERIMENT_LOG_PATH.exists() or EXPERIMENT_LOG_PATH.stat().st_size == 0
    )

    with EXPERIMENT_LOG_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=EXPERIMENT_LOG_COLUMNS, extrasaction="ignore"
        )
        if write_header:
            writer.writeheader()
        writer.writerow({column: row.get(column, "") for column in EXPERIMENT_LOG_COLUMNS})
