"""Post-hoc probability ensembling and directional symmetrization for DiCo-NLI."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from common.data import LABELS, REVERSE
from evaluation_functions.scorer import score_files

LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}
REV_PERM = [LABEL2ID[REVERSE[label]] for label in LABELS]


def get_text_columns(df: pd.DataFrame) -> tuple[str, str]:
    """Return the premise and hypothesis column names from the DataFrame."""
    if "text1" in df.columns and "text2" in df.columns:
        return "text1", "text2"
    if "premise" in df.columns and "hypothesis" in df.columns:
        return "premise", "hypothesis"
    raise ValueError(
        f"Expected ('text1', 'text2') or ('premise', 'hypothesis') in columns: {list(df.columns)}"
    )


def symmetrize_probabilities(
    probs: np.ndarray,
    premises: list[str],
    hypotheses: list[str],
) -> tuple[np.ndarray, int]:
    """Symmetrize pair probabilities via exact (premise, hypothesis) <-> (hypothesis, premise) lookup."""
    sym_probs = probs.copy()
    pair_to_idx: dict[tuple[str, str], int] = {}
    for idx, (p, h) in enumerate(zip(premises, hypotheses)):
        pair_to_idx[(p, h)] = idx

    matched_pairs = 0
    for idx, (p, h) in enumerate(zip(premises, hypotheses)):
        rev_idx = pair_to_idx.get((h, p))
        if rev_idx is not None and idx < rev_idx:
            p_ab = probs[idx]
            p_ba = probs[rev_idx]
            sym_ab = 0.5 * (p_ab + p_ba[REV_PERM])
            sym_ba = 0.5 * (p_ba + p_ab[REV_PERM])
            sym_probs[idx] = sym_ab
            sym_probs[rev_idx] = sym_ba
            matched_pairs += 1

    return sym_probs, matched_pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ensemble and symmetrize DiCo-NLI model probability arrays."
    )
    parser.add_argument(
        "--probs_files",
        type=str,
        nargs="+",
        required=True,
        help="One or more .npy probability arrays of shape (N, 4).",
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        required=True,
        help="Input CSV containing instance_id and text1/text2 (or premise/hypothesis).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        required=True,
        help="Output submission CSV path (instance_id,label).",
    )
    parser.add_argument(
        "--gold_csv",
        type=str,
        default=None,
        help="Optional gold reference CSV to score predictions via evaluation_functions.",
    )
    parser.add_argument(
        "--scores_dir",
        type=str,
        default=None,
        help="Optional directory to write scores.json and scores.txt.",
    )
    parser.add_argument(
        "--no_symmetrize",
        action="store_true",
        help="Disable directional symmetrization (only ensemble).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    df = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False)
    if "instance_id" not in df.columns:
        raise ValueError(f"Missing 'instance_id' column in {args.input_csv}")
    col1, col2 = get_text_columns(df)

    prob_arrays = [np.load(p) for p in args.probs_files]
    for path, arr in zip(args.probs_files, prob_arrays):
        if len(arr) != len(df):
            raise ValueError(
                f"Length mismatch: {path} has {len(arr)} rows, {args.input_csv} has {len(df)} rows."
            )

    avg_probs = np.mean(prob_arrays, axis=0)
    if args.no_symmetrize:
        final_probs = avg_probs
        matched = 0
    else:
        final_probs, matched = symmetrize_probabilities(
            avg_probs, df[col1].tolist(), df[col2].tolist()
        )

    pred_ids = np.argmax(final_probs, axis=-1)
    pred_labels = [ID2LABEL[int(idx)] for idx in pred_ids]

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": df["instance_id"], "label": pred_labels}).to_csv(
        out_path, index=False
    )
    print(
        f"Saved predictions to {out_path} "
        f"(ensembled {len(prob_arrays)} array(s), symmetrized {matched} pair(s))."
    )

    if args.gold_csv:
        scores_dir = Path(args.scores_dir) if args.scores_dir else out_path.parent / "scores"
        report = score_files(args.gold_csv, out_path, output_dir=scores_dir, write_outputs=True)
        payload = report.to_dict()
        cls = payload["classification"]
        print(
            f"[Scored] weighted_f1={payload['weighted_f1']:.4f} "
            f"soft_cons={payload['soft_cons']:.4f} "
            f"hard_cons={payload['hard_cons']:.4f} "
            f"macro_f1={cls['macro_f1']:.4f} "
            f"accuracy={cls['accuracy']:.4f}"
        )


if __name__ == "__main__":
    main()

