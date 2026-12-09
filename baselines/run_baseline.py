"""CPU-only Track 1 baselines for SemEval-2027 DiCo-NLI.

This module intentionally has no torch or transformers imports.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common.data import load_split
from common.logging_utils import append_experiment_row
from common.seeds import set_all_seeds

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK = 1


def majority_predict(train_df: pd.DataFrame, dev_df: pd.DataFrame) -> list[str]:
    """Predict the most frequent training label for every dev instance."""
    majority_label = train_df["label"].value_counts().idxmax()
    return [majority_label] * len(dev_df)


def tfidf_pair_lr_predict(
    train_df: pd.DataFrame, dev_df: pd.DataFrame, seed: int
) -> list[str]:
    """Character TF-IDF on text1/text2 + |v1 - v2| with logistic regression.

    This mirrors the legacy ``tfidf_pair_lr`` implementation that produced the
    expected dev scores: one shared ``char_wb`` vectorizer is fit on the train
    text1 + text2 strings, then text1 and text2 are transformed separately and
    hstacked with their absolute difference.
    """
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    vectorizer.fit(train_df["text1"].tolist() + train_df["text2"].tolist())

    v1_train = vectorizer.transform(train_df["text1"].tolist())
    v2_train = vectorizer.transform(train_df["text2"].tolist())
    x_train = hstack([v1_train, v2_train, abs(v1_train - v2_train)])

    v1_dev = vectorizer.transform(dev_df["text1"].tolist())
    v2_dev = vectorizer.transform(dev_df["text2"].tolist())
    x_dev = hstack([v1_dev, v2_dev, abs(v1_dev - v2_dev)])

    classifier = LogisticRegression(max_iter=2000, random_state=seed)
    classifier.fit(x_train, train_df["label"].tolist())
    return classifier.predict(x_dev).tolist()


def score_with_official_scorer(
    gold_path: Path, prediction_path: Path, output_dir: Path
) -> dict[str, float]:
    """Run the official scorer from the repo root and read scores.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "evaluation_functions",
        "--gold",
        str(gold_path),
        "--predictions",
        str(prediction_path),
        "--output-dir",
        str(output_dir),
    ]
    subprocess.run(command, cwd=REPO_ROOT, check=True)

    with (output_dir / "scores.json").open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    classification = payload["classification"]
    consistency = payload["consistency"]
    return {
        "weighted_f1": classification["weighted_f1"],
        "macro_f1": classification["macro_f1"],
        "accuracy": classification["accuracy"],
        "soft_cons": consistency["soft_cons"],
        "hard_cons": consistency["hard_cons"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1 CPU baselines.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    train_df = load_split(track=TRACK, split="train", kind="reference")
    dev_df = load_split(track=TRACK, split="dev", kind="reference")
    gold_path = REPO_ROOT / "final_data" / "dev" / f"dico_nli_dev_track{TRACK}_reference.csv"

    systems = {
        "majority": lambda: majority_predict(train_df, dev_df),
        "tfidf_pair_lr": lambda: tfidf_pair_lr_predict(train_df, dev_df, args.seed),
    }

    results = []
    for system_name, runner in systems.items():
        predictions = runner()
        run_name = f"{system_name}_seed{args.seed}"
        run_dir = REPO_ROOT / "experiments" / "baselines" / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = run_dir / "dev_predictions.csv"

        output_df = pd.DataFrame(
            {"instance_id": dev_df["instance_id"], "label": predictions}
        )
        assert list(output_df.columns) == ["instance_id", "label"]
        assert output_df["instance_id"].is_unique
        output_df.to_csv(prediction_path, index=False)

        metrics = score_with_official_scorer(
            gold_path, prediction_path, run_dir / "scores"
        )
        append_experiment_row(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_name": run_name,
                "track": TRACK,
                "method": system_name,
                "backbone": "none",
                "seed": args.seed,
                "lam": "",
                "lr": "",
                "epochs": "",
                "batch_size": "",
                "max_length": "",
                "dev_weighted_f1": metrics["weighted_f1"],
                "dev_soft_cons": metrics["soft_cons"],
                "dev_hard_cons": metrics["hard_cons"],
                "dev_macro_f1": metrics["macro_f1"],
                "dev_accuracy": metrics["accuracy"],
                "config_path": "",
                "predictions_path": str(prediction_path.relative_to(REPO_ROOT)),
            }
        )
        results.append({"system": system_name, **metrics})

    header = (
        f"{'system':<16}{'weighted_f1':>12}{'soft_cons':>11}"
        f"{'hard_cons':>11}{'macro_f1':>10}{'accuracy':>10}"
    )
    print(f"\nTrack 1 dev results (seed={args.seed}):")
    print(header)
    print("-" * len(header))
    for result in results:
        print(
            f"{result['system']:<16}{result['weighted_f1']:>12.4f}"
            f"{result['soft_cons']:>11.4f}{result['hard_cons']:>11.4f}"
            f"{result['macro_f1']:>10.4f}{result['accuracy']:>10.4f}"
        )


if __name__ == "__main__":
    main()
