"""Cross-encoder fine-tuning script for SemEval-2027 DiCo-NLI."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from common.data import LABELS, REVERSE, load_split
from common.logging_utils import append_experiment_row
from common.seeds import set_all_seeds
from evaluation_functions.scorer import score_files

LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(LABELS)}
REV_PERM = [LABEL2ID[REVERSE[label]] for label in LABELS]


class PairDataset(Dataset):
    """Tokenized (premise, hypothesis) pair dataset."""

    def __init__(self, encodings: dict[str, list[list[int]]], labels: list[int] | None = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {key: val[idx] for key, val in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


class PairedTrainDataset(Dataset):
    """Training dataset grouping reversible (x, x_rev) pairs together."""

    def __init__(
        self,
        df: pd.DataFrame,
        encodings: dict[str, list[list[int]]],
        labels: list[int],
    ):
        self.items: list[dict[str, Any]] = []
        id_to_idx = {iid: idx for idx, iid in enumerate(df["instance_id"])}
        visited: set[int] = set()

        def _make_item(idx: int) -> dict[str, Any]:
            item = {key: val[idx] for key, val in encodings.items()}
            item["labels"] = labels[idx]
            return item

        for idx in range(len(df)):
            if idx in visited:
                continue
            rid = df.iloc[idx]["reverse_pair_id"].strip()
            if rid and rid in id_to_idx and id_to_idx[rid] != idx:
                rev_idx = id_to_idx[rid]
                visited.add(idx)
                visited.add(rev_idx)
                self.items.append(
                    {
                        "x": _make_item(idx),
                        "x_rev": _make_item(rev_idx),
                        "is_pair": True,
                    }
                )
            else:
                visited.add(idx)
                self.items.append(
                    {
                        "x": _make_item(idx),
                        "x_rev": None,
                        "is_pair": False,
                    }
                )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


class PairedCollator:
    """Collator that flattens (x, x_rev) pairs into a batch and tracks pair indices."""

    def __init__(self, tokenizer: AutoTokenizer):
        self.base_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        flat_items: list[dict[str, Any]] = []
        pair_indices: list[tuple[int, int]] = []

        for entry in batch:
            idx_x = len(flat_items)
            flat_items.append(entry["x"])
            if entry["is_pair"]:
                idx_rev = len(flat_items)
                flat_items.append(entry["x_rev"])
                pair_indices.append((idx_x, idx_rev))

        model_inputs = self.base_collator(flat_items)
        if pair_indices:
            pair_tensor = torch.tensor(pair_indices, dtype=torch.long)
        else:
            pair_tensor = torch.empty((0, 2), dtype=torch.long)

        return {"model_inputs": model_inputs, "pair_indices": pair_tensor}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a cross-encoder on DiCo-NLI.")
    parser.add_argument("--config", type=str, default=None, help="Optional JSON config path.")
    parser.add_argument("--track", type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--consistency_lambda", type=float, default=None)
    parser.add_argument("--eval_only", action="store_true", help="Evaluate checkpoint without training.")
    parser.add_argument("--eval_tracks", type=int, nargs="+", default=None, help="Tracks to evaluate in --eval_only mode.")
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()

    cfg: dict[str, Any] = {}
    if args.config:
        with Path(args.config).open("r", encoding="utf-8") as f:
            cfg = json.load(f)

    defaults = {
        "track": 1,
        "model_name": "microsoft/deberta-v3-base",
        "seed": 42,
        "epochs": 4,
        "batch_size": 16,
        "lr": 2e-5,
        "max_len": 128,
        "consistency_lambda": 0.0,
    }
    for key, default_val in defaults.items():
        cli_val = getattr(args, key)
        if cli_val is None:
            setattr(args, key, cfg.get(key, default_val))

    return args


def compute_symmetric_kl(
    logits: torch.Tensor,
    pair_indices: torch.Tensor,
    rev_perm: torch.Tensor,
) -> torch.Tensor:
    """Compute symmetric KL divergence between P(y|x) and Rev(P(y|x_rev))."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()

    idx1 = pair_indices[:, 0]
    idx2 = pair_indices[:, 1]

    p1 = probs[idx1]
    lp1 = log_probs[idx1]
    p2_rev = probs[idx2][:, rev_perm]
    lp2_rev = log_probs[idx2][:, rev_perm]

    kl_12 = F.kl_div(lp2_rev, p1, reduction="batchmean")
    kl_21 = F.kl_div(lp1, p2_rev, reduction="batchmean")
    return 0.5 * (kl_12 + kl_21)


@torch.no_grad()
def predict_probs(
    model: AutoModelForSequenceClassification,
    dataloader: DataLoader,
    device: torch.device,
    use_fp16: bool,
) -> np.ndarray:
    """Run inference and return (N, num_labels) softmax probabilities."""
    model.eval()
    all_probs = []
    for batch in dataloader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_fp16):
            outputs = model(**inputs)
        probs = torch.softmax(outputs.logits.float(), dim=-1).cpu().numpy()
        all_probs.append(probs)
    return np.concatenate(all_probs, axis=0)


@torch.no_grad()
def evaluate_checkpoint(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    track: int,
    args: argparse.Namespace,
    output_dir: Path,
    device: torch.device,
    use_fp16: bool,
) -> None:
    """Evaluate a checkpoint on a single track's dev split and save predictions/probs/scores."""
    dev_df = load_split(track, "dev", "reference")
    gold_path = Path(f"final_data/dev/dico_nli_dev_track{track}_reference.csv")

    dev_enc = tokenizer(
        dev_df["text1"].tolist(),
        dev_df["text2"].tolist(),
        truncation=True,
        max_length=args.max_len,
        padding=False,
    )
    dev_dataset = PairDataset(dev_enc)
    dev_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=dev_collator,
    )

    dev_probs = predict_probs(model, dev_loader, device, use_fp16)
    pred_ids = np.argmax(dev_probs, axis=-1)
    pred_labels = [ID2LABEL[int(idx)] for idx in pred_ids]

    pred_path = output_dir / f"dev_track{track}_predictions.csv"
    pd.DataFrame({"instance_id": dev_df["instance_id"], "label": pred_labels}).to_csv(
        pred_path, index=False
    )
    np.save(output_dir / f"dev_track{track}_probs.npy", dev_probs)
    with (output_dir / f"dev_track{track}_ids.json").open("w", encoding="utf-8") as f:
        json.dump(dev_df["instance_id"].tolist(), f, indent=2)

    report = score_files(
        gold_path,
        pred_path,
        output_dir=output_dir / f"scores_track{track}",
        write_outputs=True,
    )
    payload = report.to_dict()
    cls = payload["classification"]

    method_name = "cross_encoder_kl" if args.consistency_lambda > 0.0 else "cross_encoder"
    run_name = f"{method_name}_{Path(args.model_name).name}_eval_track{track}_seed{args.seed}"
    append_experiment_row(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": run_name,
            "track": track,
            "method": f"{method_name}_eval",
            "backbone": args.model_name,
            "seed": args.seed,
            "lam": args.consistency_lambda,
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_length": args.max_len,
            "dev_weighted_f1": payload["weighted_f1"],
            "dev_soft_cons": payload["soft_cons"],
            "dev_hard_cons": payload["hard_cons"],
            "dev_macro_f1": cls["macro_f1"],
            "dev_accuracy": cls["accuracy"],
            "config_path": args.config or "",
            "predictions_path": str(pred_path),
        }
    )
    print(
        f"[Eval Track {track}] weighted_f1={payload['weighted_f1']:.4f} "
        f"soft_cons={payload['soft_cons']:.4f} hard_cons={payload['hard_cons']:.4f}"
    )


def main() -> None:
    args = parse_args()
    set_all_seeds(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_dir = output_dir / "best_checkpoint"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"

    if args.eval_only:
        ckpt_dir = best_ckpt_dir if best_ckpt_dir.exists() else output_dir
        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
        model.to(device)
        eval_tracks = args.eval_tracks if args.eval_tracks else [args.track]
        for track in eval_tracks:
            evaluate_checkpoint(model, tokenizer, track, args, output_dir, device, use_fp16)
        return

    train_df = load_split(args.track, "train", "reference")
    dev_df = load_split(args.track, "dev", "reference")
    gold_path = Path(f"final_data/dev/dico_nli_dev_track{args.track}_reference.csv")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_enc = tokenizer(
        train_df["text1"].tolist(),
        train_df["text2"].tolist(),
        truncation=True,
        max_length=args.max_len,
        padding=False,
    )
    dev_enc = tokenizer(
        dev_df["text1"].tolist(),
        dev_df["text2"].tolist(),
        truncation=True,
        max_length=args.max_len,
        padding=False,
    )

    train_labels = [LABEL2ID[lbl] for lbl in train_df["label"]]
    train_dataset = PairedTrainDataset(train_df, train_enc, train_labels)
    dev_dataset = PairDataset(dev_enc)

    train_collator = PairedCollator(tokenizer=tokenizer)
    dev_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=train_collator,
    )
    dev_loader = DataLoader(
        dev_dataset,
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=dev_collator,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = device.type == "cuda"
    model.to(device)
    rev_perm_tensor = torch.tensor(REV_PERM, dtype=torch.long, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_hard_cons = -1.0
    best_probs: np.ndarray | None = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            optimizer.zero_grad()
            model_inputs = {k: v.to(device) for k, v in batch["model_inputs"].items()}
            pair_indices = batch["pair_indices"].to(device)

            with torch.amp.autocast("cuda", enabled=use_fp16):
                outputs = model(**model_inputs)
                loss = outputs.loss
                if args.consistency_lambda > 0.0 and pair_indices.numel() > 0:
                    kl_loss = compute_symmetric_kl(
                        outputs.logits, pair_indices, rev_perm_tensor
                    )
                    loss = loss + args.consistency_lambda * kl_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        dev_probs = predict_probs(model, dev_loader, device, use_fp16)
        pred_ids = np.argmax(dev_probs, axis=-1)
        pred_labels = [ID2LABEL[int(idx)] for idx in pred_ids]

        epoch_pred_path = output_dir / f"dev_predictions_epoch{epoch}.csv"
        pd.DataFrame({"instance_id": dev_df["instance_id"], "label": pred_labels}).to_csv(
            epoch_pred_path, index=False
        )
        report = score_files(gold_path, epoch_pred_path, write_outputs=False)
        payload = report.to_dict()
        hard_cons = payload["hard_cons"]
        soft_cons = payload["soft_cons"]
        weighted_f1 = payload["weighted_f1"]

        print(
            f"Epoch {epoch}: loss={avg_loss:.4f} "
            f"weighted_f1={weighted_f1:.4f} soft_cons={soft_cons:.4f} hard_cons={hard_cons:.4f}"
        )

        if hard_cons > best_hard_cons:
            best_hard_cons = hard_cons
            best_probs = dev_probs
            best_ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_ckpt_dir)
            tokenizer.save_pretrained(best_ckpt_dir)

    assert best_probs is not None
    best_pred_ids = np.argmax(best_probs, axis=-1)
    best_pred_labels = [ID2LABEL[int(idx)] for idx in best_pred_ids]

    pred_path = output_dir / "dev_predictions.csv"
    pd.DataFrame({"instance_id": dev_df["instance_id"], "label": best_pred_labels}).to_csv(
        pred_path, index=False
    )

    np.save(output_dir / "dev_probs.npy", best_probs)
    with (output_dir / "dev_ids.json").open("w", encoding="utf-8") as f:
        json.dump(dev_df["instance_id"].tolist(), f, indent=2)

    final_report = score_files(
        gold_path,
        pred_path,
        output_dir=output_dir / "scores",
        write_outputs=True,
    )
    final_payload = final_report.to_dict()
    cls = final_payload["classification"]

    method_name = "cross_encoder_kl" if args.consistency_lambda > 0.0 else "cross_encoder"
    run_name = f"{method_name}_{Path(args.model_name).name}_track{args.track}_seed{args.seed}"
    append_experiment_row(
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_name": run_name,
            "track": args.track,
            "method": method_name,
            "backbone": args.model_name,
            "seed": args.seed,
            "lam": args.consistency_lambda,
            "lr": args.lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_length": args.max_len,
            "dev_weighted_f1": final_payload["weighted_f1"],
            "dev_soft_cons": final_payload["soft_cons"],
            "dev_hard_cons": final_payload["hard_cons"],
            "dev_macro_f1": cls["macro_f1"],
            "dev_accuracy": cls["accuracy"],
            "config_path": args.config or "",
            "predictions_path": str(pred_path),
        }
    )
    print(
        f"Best checkpoint saved to {best_ckpt_dir} | "
        f"weighted_f1={final_payload['weighted_f1']:.4f} "
        f"soft_cons={final_payload['soft_cons']:.4f} "
        f"hard_cons={final_payload['hard_cons']:.4f}"
    )


if __name__ == "__main__":
    main()
