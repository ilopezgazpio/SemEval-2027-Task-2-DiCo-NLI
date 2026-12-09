"""Fine-tune a DeBERTa cross-encoder on Track 1 of SemEval-2027 DiCo-NLI.

Methods:
    A: keep one direction per reverse pair, no consistency term.
    B: keep both directions per reverse pair, no consistency term.
    C: keep both directions per reverse pair, add the paired consistency term.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from common.data import LABELS, REVERSE, load_csv
from common.logging_utils import append_experiment_row
from common.seeds import set_all_seeds

REPO_ROOT = Path(__file__).resolve().parents[1]
TRACK = 1

LABEL2ID = {label: index for index, label in enumerate(LABELS)}
ID2LABEL = {index: label for index, label in enumerate(LABELS)}
REV_PERM = tuple(LABEL2ID[REVERSE[label]] for label in LABELS)
assert REV_PERM == (0, 2, 1, 3), f"Unexpected REV permutation: {REV_PERM}"


def build_groups(
    df: pd.DataFrame, method: str
) -> tuple[list[dict[str, int | None]], int]:
    """Group rows so reciprocal pairs stay in the same training batch.

    Method A keeps only the first direction of each pair. Methods B and C keep
    both directions. Unpaired rows (for example NEGATIVE_OTHER) are kept once.
    """
    id_to_index = {
        instance_id: index for index, instance_id in enumerate(df["instance_id"].tolist())
    }
    visited: set[int] = set()
    groups: list[dict[str, int | None]] = []
    pair_count = 0

    for index in range(len(df)):
        if index in visited:
            continue

        reverse_id = str(df.iloc[index]["reverse_pair_id"]).strip()
        reverse_index = id_to_index.get(reverse_id) if reverse_id else None

        if (
            reverse_index is not None
            and reverse_index != index
            and reverse_index not in visited
        ):
            visited.add(index)
            visited.add(reverse_index)
            pair_count += 1
            if method == "A":
                groups.append({"x": index, "x_rev": None})
            else:
                groups.append({"x": index, "x_rev": reverse_index})
        else:
            visited.add(index)
            groups.append({"x": index, "x_rev": None})

    return groups, pair_count


class GroupedDataset(Dataset):
    """Dataset whose items are one row or one reciprocal pair of rows."""

    def __init__(self, groups, encodings, labels):
        self.groups = groups
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.groups)

    def __getitem__(self, index: int) -> dict:
        group = self.groups[index]

        def make_item(row_index: int) -> dict:
            item = {
                key: values[row_index] for key, values in self.encodings.items()
            }
            item["labels"] = self.labels[row_index]
            return item

        return {
            "x": make_item(group["x"]),
            "x_rev": make_item(group["x_rev"])
            if group["x_rev"] is not None
            else None,
        }


class EvalDataset(Dataset):
    """Flat tokenized dataset used only for dev inference."""

    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, index: int) -> dict:
        return {key: values[index] for key, values in self.encodings.items()}


class GroupedCollator:
    """Flatten grouped items into a padded batch and track pair indices."""

    def __init__(self, tokenizer):
        from transformers import DataCollatorWithPadding

        self.base = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, batch: list[dict]) -> dict:
        flat_items = []
        pair_indices = []

        for group in batch:
            x_index = len(flat_items)
            flat_items.append(group["x"])
            if group["x_rev"] is not None:
                rev_index = len(flat_items)
                flat_items.append(group["x_rev"])
                pair_indices.append((x_index, rev_index))

        model_inputs = self.base(flat_items)
        if pair_indices:
            pairs = torch.tensor(pair_indices, dtype=torch.long)
        else:
            pairs = torch.empty((0, 2), dtype=torch.long)

        return {"model_inputs": model_inputs, "pair_indices": pairs}


def compute_consistency_loss(
    logits: torch.Tensor,
    pair_indices: torch.Tensor,
    rev_perm,
) -> torch.Tensor:
    """Mean squared distance between p(x) and Rev(p(x_rev)) over pairs.

    Items without a reverse pair are not in ``pair_indices`` and therefore do
    not contribute. A batch with no pairs returns a zero loss.
    """
    if pair_indices.numel() == 0:
        return logits.new_zeros(())

    probabilities = torch.softmax(logits.float(), dim=-1)
    permutation = torch.as_tensor(rev_perm, dtype=torch.long, device=logits.device)
    p_x = probabilities[pair_indices[:, 0]]
    p_rev = probabilities[pair_indices[:, 1]][:, permutation]
    return ((p_x - p_rev) ** 2).sum(dim=-1).mean()


def assert_consistency_mask(mask_sum: int, lam: float) -> None:
    """Require at least one reverse pair when the consistency term is enabled."""
    if lam > 0:
        assert mask_sum > 0, (
            "lam > 0 requires at least one reverse pair in the training data, "
            "but none were found."
        )


def write_predictions(path, instance_ids, labels) -> None:
    """Write exactly instance_id,label and assert no duplicate ids."""
    instance_ids = list(instance_ids)
    labels = list(labels)
    assert len(instance_ids) == len(labels), "instance_id/label length mismatch"
    assert len(set(instance_ids)) == len(instance_ids), (
        "duplicate instance_id in predictions"
    )

    frame = pd.DataFrame({"instance_id": instance_ids, "label": labels})
    assert list(frame.columns) == ["instance_id", "label"]
    frame.to_csv(path, index=False)


@torch.no_grad()
def predict_logits(model, loader, device: torch.device) -> torch.Tensor:
    """Return dev logits in the loader's order."""
    model.eval()
    all_logits = []
    for batch in loader:
        inputs = {key: value.to(device) for key, value in batch.items()}
        all_logits.append(model(**inputs).logits.float().cpu())
    return torch.cat(all_logits, dim=0)


def run_official_scorer(gold_path, prediction_path, output_dir: Path) -> None:
    """Run the official scorer from the repo root with the same interpreter."""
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


def read_scores(scores_dir: Path) -> dict[str, float]:
    """Read the official scorer's scores.json using its real key names."""
    with (scores_dir / "scores.json").open("r", encoding="utf-8") as handle:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune DeBERTa on Track 1 of DiCo-NLI."
    )
    parser.add_argument("--method", choices=["A", "B", "C"], required=True)
    parser.add_argument(
        "--lam",
        type=float,
        default=None,
        help="Consistency weight for method C. Defaults to 1.0; ignored for A/B.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="microsoft/mdeberta-v3-base")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even if out_dir/scores/scores.txt already exists.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_path = Path(args.train).resolve()
    dev_path = Path(args.dev).resolve()
    out_dir = Path(args.out_dir).resolve()

    lam_was_set = args.lam is not None
    lam_requested = 1.0 if args.lam is None else args.lam
    if args.method in ("A", "B") and lam_was_set:
        print(
            f"WARNING: --lam is ignored for method {args.method}; "
            "consistency is disabled."
        )
    effective_lam = 0.0 if args.method in ("A", "B") else lam_requested

    scores_path = out_dir / "scores" / "scores.txt"
    if scores_path.exists() and not args.force:
        print(f"Skipping: {scores_path} already exists (use --force to re-run).")
        return

    set_all_seeds(args.seed)
    try:
        train_df = load_csv(train_path, require_reverse=True)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    dev_df = load_csv(dev_path)

    assert dev_df["instance_id"].is_unique, "Duplicate dev instance_id"

    unknown_train = sorted(set(train_df["label"]) - set(LABELS))
    if unknown_train:
        raise SystemExit(f"ERROR: unknown train labels: {unknown_train}")
    unknown_dev = sorted(set(dev_df["label"]) - set(LABELS))
    if unknown_dev:
        raise SystemExit(f"ERROR: unknown dev labels: {unknown_dev}")

    groups, pair_count = build_groups(train_df, args.method)
    assert_consistency_mask(pair_count, effective_lam)

    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        get_linear_schedule_with_warmup,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model.float()

    train_encodings = tokenizer(
        train_df["text1"].tolist(),
        train_df["text2"].tolist(),
        truncation=True,
        max_length=args.max_length,
        padding=False,
    )
    dev_encodings = tokenizer(
        dev_df["text1"].tolist(),
        dev_df["text2"].tolist(),
        truncation=True,
        max_length=args.max_length,
        padding=False,
    )
    train_labels = [LABEL2ID[label] for label in train_df["label"].tolist()]

    train_dataset = GroupedDataset(groups, train_encodings, train_labels)
    dev_dataset = EvalDataset(dev_encodings)
    train_collator = GroupedCollator(tokenizer)
    dev_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_collator,
        generator=generator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=dev_collator,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = max(1, len(train_loader) * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(args.warmup * total_steps),
        num_training_steps=total_steps,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if args.save_model:
        best_model_path = out_dir / "model.pt"
        temp_dir = None
    else:
        temp_dir = Path(tempfile.mkdtemp(prefix="dico_nli_"))
        best_model_path = temp_dir / "best_model.pt"

    from evaluation_functions.scorer import score_files

    best_hard_cons = float("-inf")
    best_pred_labels = None
    best_metrics = None
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        batches = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            model_inputs = {
                key: value.to(device)
                for key, value in batch["model_inputs"].items()
            }
            pair_indices = batch["pair_indices"].to(device)

            outputs = model(**model_inputs)
            loss = outputs.loss
            if effective_lam > 0 and pair_indices.numel() > 0:
                loss = loss + effective_lam * compute_consistency_loss(
                    outputs.logits, pair_indices, REV_PERM
                )

            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
            batches += 1

        average_loss = total_loss / max(1, batches)
        logits = predict_logits(model, dev_loader, device)
        prediction_ids = torch.argmax(logits, dim=-1).tolist()
        prediction_labels = [ID2LABEL[int(index)] for index in prediction_ids]

        with tempfile.TemporaryDirectory() as temp_dir_for_epoch:
            epoch_prediction_path = (
                Path(temp_dir_for_epoch) / "dev_predictions.csv"
            )
            write_predictions(
                epoch_prediction_path, dev_df["instance_id"], prediction_labels
            )
            report = score_files(
                dev_path,
                epoch_prediction_path,
                output_dir=None,
                write_outputs=False,
            )
            metrics = {
                "weighted_f1": report.weighted_f1,
                "macro_f1": report.classification.macro_f1,
                "accuracy": report.classification.accuracy,
                "soft_cons": report.soft_cons,
                "hard_cons": report.hard_cons,
            }

        print(
            f"Epoch {epoch}/{args.epochs}: loss={average_loss:.4f} "
            f"weighted_f1={metrics['weighted_f1']:.4f} "
            f"soft_cons={metrics['soft_cons']:.4f} "
            f"hard_cons={metrics['hard_cons']:.4f}"
        )

        if metrics["hard_cons"] > best_hard_cons:
            best_hard_cons = metrics["hard_cons"]
            best_pred_labels = prediction_labels
            best_metrics = metrics
            best_epoch = epoch
            torch.save(model.state_dict(), best_model_path)

    assert best_pred_labels is not None and best_metrics is not None

    prediction_path = out_dir / "dev_predictions.csv"
    write_predictions(prediction_path, dev_df["instance_id"], best_pred_labels)

    run_official_scorer(dev_path, prediction_path, out_dir / "scores")
    final_metrics = read_scores(out_dir / "scores")

    config = {
        "track": TRACK,
        "method": args.method,
        "lam_requested": lam_requested,
        "lam_effective": effective_lam,
        "model": args.model,
        "seed": args.seed,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "warmup": args.warmup,
        "wd": args.wd,
        "train": str(train_path),
        "dev": str(dev_path),
        "train_rows": len(train_df),
        "dev_rows": len(dev_df),
        "reverse_pairs": pair_count,
        "best_epoch": best_epoch,
        "device": str(device),
        "save_model": args.save_model,
    }
    with (out_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    if temp_dir is not None:
        shutil.rmtree(temp_dir, ignore_errors=True)

    run_name = (
        f"deberta_{args.method}_{Path(args.model).name}"
        f"_track{TRACK}_seed{args.seed}"
    )
    if args.method == "C":
        run_name += f"_lam{effective_lam:g}"

    append_experiment_row(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": run_name,
            "track": TRACK,
            "method": args.method,
            "backbone": args.model,
            "seed": args.seed,
            "lam": effective_lam,
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_length": args.max_length,
            "dev_weighted_f1": final_metrics["weighted_f1"],
            "dev_soft_cons": final_metrics["soft_cons"],
            "dev_hard_cons": final_metrics["hard_cons"],
            "dev_macro_f1": final_metrics["macro_f1"],
            "dev_accuracy": final_metrics["accuracy"],
            "config_path": str(out_dir / "config.json"),
            "predictions_path": str(prediction_path),
        }
    )

    print(
        f"Best epoch {best_epoch} | weighted_f1={final_metrics['weighted_f1']:.4f} "
        f"soft_cons={final_metrics['soft_cons']:.4f} "
        f"hard_cons={final_metrics['hard_cons']:.4f}"
    )
    print(f"Predictions: {prediction_path}")
    print(f"Scores: {out_dir / 'scores' / 'scores.json'}")
    if args.save_model:
        print(f"Model: {best_model_path}")


if __name__ == "__main__":
    main()
