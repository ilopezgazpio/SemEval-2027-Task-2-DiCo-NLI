"""Baseline systems for SemEval-2027 DiCo-NLI."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from common.data import load_split
from common.logging_utils import append_experiment_row
from common.seeds import set_all_seeds


def run_majority(train_df, dev_df):
    """Predict the most frequent training label for all dev instances."""
    majority_label = train_df["label"].value_counts().idxmax()
    return [majority_label] * len(dev_df)


def run_tfidf_concat_lr(train_df, dev_df, seed: int):
    """Character n-gram TF-IDF on 'text1 [SEP] text2' + LogisticRegression."""
    train_texts = (train_df["text1"] + " [SEP] " + train_df["text2"]).tolist()
    dev_texts = (dev_df["text1"] + " [SEP] " + dev_df["text2"]).tolist()

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    x_train = vec.fit_transform(train_texts)
    x_dev = vec.transform(dev_texts)

    clf = LogisticRegression(max_iter=2000, class_weight=None, random_state=seed)
    clf.fit(x_train, train_df["label"].tolist())
    return clf.predict(x_dev).tolist()


def run_tfidf_pair_lr(train_df, dev_df, seed: int):
    """TF-IDF features for text1, text2, and |v1 - v2| + LogisticRegression."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2)
    vec.fit(train_df["text1"].tolist() + train_df["text2"].tolist())

    v1_train = vec.transform(train_df["text1"].tolist())
    v2_train = vec.transform(train_df["text2"].tolist())
    x_train = hstack([v1_train, v2_train, abs(v1_train - v2_train)])

    v1_dev = vec.transform(dev_df["text1"].tolist())
    v2_dev = vec.transform(dev_df["text2"].tolist())
    x_dev = hstack([v1_dev, v2_dev, abs(v1_dev - v2_dev)])

    clf = LogisticRegression(max_iter=2000, class_weight=None, random_state=seed)
    clf.fit(x_train, train_df["label"].tolist())
    return clf.predict(x_dev).tolist()


def score_predictions(gold_path: Path, pred_path: Path, out_dir: Path) -> dict:
    """Run the official scorer and return extracted metrics from scores.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "evaluation_functions",
        "--gold",
        str(gold_path),
        "--predictions",
        str(pred_path),
        "--output-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True)

    scores_path = out_dir / "scores.json"
    with scores_path.open("r", encoding="utf-8") as f:
        scores = json.load(f)

    cls = scores["classification"]
    cons = scores["consistency"]
    return {
        "weighted_f1": cls["weighted_f1"],
        "macro_f1": cls["macro_f1"],
        "accuracy": cls["accuracy"],
        "soft_cons": cons["soft_cons"],
        "hard_cons": cons["hard_cons"],
    }


def main():
    parser = argparse.ArgumentParser(description="Run DiCo-NLI baselines.")
    parser.add_argument("--track", type=int, required=True, choices=[1, 2, 3, 4])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    train_df = load_split(args.track, "train", "reference")
    dev_df = load_split(args.track, "dev", "reference")
    gold_path = Path(f"final_data/dev/dico_nli_dev_track{args.track}_reference.csv")

    systems = {
        "majority": lambda: run_majority(train_df, dev_df),
        "tfidf_concat_lr": lambda: run_tfidf_concat_lr(train_df, dev_df, args.seed),
        "tfidf_pair_lr": lambda: run_tfidf_pair_lr(train_df, dev_df, args.seed),
    }

    for system_name, runner in systems.items():
        preds = runner()
        run_name = f"{system_name}_track{args.track}_seed{args.seed}"
        run_dir = Path("experiments/baselines") / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

        pred_path = run_dir / "dev_predictions.csv"
        out_df = dev_df[["instance_id"]].copy()
        out_df["label"] = preds
        out_df.to_csv(pred_path, index=False)

        metrics = score_predictions(gold_path, pred_path, run_dir / "scores")
        append_experiment_row(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "run_name": run_name,
                "track": args.track,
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
                "predictions_path": str(pred_path),
            }
        )
        print(
            f"[{run_name}] weighted_f1={metrics['weighted_f1']:.4f} "
            f"soft_cons={metrics['soft_cons']:.4f} hard_cons={metrics['hard_cons']:.4f}"
        )


if __name__ == "__main__":
    main()

