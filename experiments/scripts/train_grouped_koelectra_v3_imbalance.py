import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_curve
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


SEED = 42
DEFAULT_MODEL_NAME = "monologg/koelectra-base-v3-discriminator"
ROOT_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT_DIR / "csv"
MODEL_DIR = ROOT_DIR / "model"


@dataclass
class TaskConfig:
    task_name: str
    folder_name: str
    train_file_template: str
    valid_file: str
    test_real_file: str
    valid_file_override: str | None = None


TASKS = [
    TaskConfig(
        task_name="sms",
        folder_name="sms(KE)",
        train_file_template="train_sms_v3_grouped_imbalance_r{ratio}.csv",
        valid_file="valid_sms_realistic_v3_grouped.csv",
        test_real_file="test_sms_realistic_v3_grouped.csv",
    ),
    TaskConfig(
        task_name="call",
        folder_name="call(KE)",
        train_file_template="train_phone_v3_grouped_imbalance_r{ratio}.csv",
        valid_file="valid_phone_realistic_v3_grouped.csv",
        test_real_file="test_phone_realistic_v3_grouped.csv",
    ),
]


class TextDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def read_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    return df


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    return float(fp / max(1, tn + fp))


def pick_threshold_by_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> dict:
    best = None
    for thr in np.linspace(0.01, 0.99, 99):
        pred = (y_prob >= thr).astype(int)
        fpr = compute_fpr(y_true, pred)
        tpr = float(((pred == 1) & (y_true == 1)).sum() / max(1, (y_true == 1).sum()))
        candidate = {"threshold": float(thr), "fpr": float(fpr), "tpr": tpr}
        if fpr <= target_fpr:
            if best is None or candidate["tpr"] > best["tpr"] or (candidate["tpr"] == best["tpr"] and candidate["fpr"] < best["fpr"]):
                best = candidate
    if best is None:
        # target FPR을 만족하는 값이 없으면 최소 FPR 지점 사용
        all_candidates = []
        for thr in np.linspace(0.01, 0.99, 99):
            pred = (y_prob >= thr).astype(int)
            fpr = compute_fpr(y_true, pred)
            tpr = float(((pred == 1) & (y_true == 1)).sum() / max(1, (y_true == 1).sum()))
            all_candidates.append({"threshold": float(thr), "fpr": float(fpr), "tpr": tpr})
        best = sorted(all_candidates, key=lambda x: (x["fpr"], -x["tpr"]))[0]
    return best


def evaluate_with_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    pred = (y_prob >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "auc": float(auc(fpr, tpr)),
        "fpr": compute_fpr(y_true, pred),
        "threshold": float(threshold),
    }


def get_probs(trainer: Trainer, dataset: TextDataset) -> np.ndarray:
    preds = trainer.predict(dataset)
    return torch.softmax(torch.tensor(preds.predictions), dim=-1)[:, 1].numpy()


def train_one_task(cfg: TaskConfig, args) -> dict:
    task_dir = MODEL_DIR / cfg.folder_name
    task_dir.mkdir(parents=True, exist_ok=True)

    train_file = args.train_file if args.train_file else cfg.train_file_template.format(ratio=args.normal_to_phish_ratio)
    train_df = read_df(CSV_DIR / train_file)
    valid_df = read_df(CSV_DIR / cfg.valid_file)
    test_real_df = read_df(CSV_DIR / cfg.test_real_file)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2)

    train_enc = tokenizer(train_df["text"].tolist(), truncation=True, padding=True, max_length=128)
    valid_enc = tokenizer(valid_df["text"].tolist(), truncation=True, padding=True, max_length=128)
    test_real_enc = tokenizer(test_real_df["text"].tolist(), truncation=True, padding=True, max_length=128)

    train_ds = TextDataset(train_enc, train_df["label"].tolist())
    valid_ds = TextDataset(valid_enc, valid_df["label"].tolist())
    test_real_ds = TextDataset(test_real_enc, test_real_df["label"].tolist())

    run_suffix = f"_r{args.normal_to_phish_ratio}"
    if args.run_tag:
        run_suffix += f"_{args.run_tag}"
    tr_args = TrainingArguments(
        output_dir=str(task_dir / f"checkpoints_imbalance{run_suffix}"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        learning_rate=2e-5,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=tr_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
    )
    trainer.train()

    model_path = task_dir / f"{cfg.task_name}_koelectra_model_v3_imbalance{run_suffix}"
    trainer.save_model(str(model_path))
    tokenizer.save_pretrained(str(model_path))

    y_valid = valid_df["label"].to_numpy(dtype=int)
    y_test = test_real_df["label"].to_numpy(dtype=int)
    p_valid = get_probs(trainer, valid_ds)
    p_test = get_probs(trainer, test_real_ds)

    tuned = pick_threshold_by_fpr(y_valid, p_valid, args.target_fpr)
    valid_tuned = evaluate_with_threshold(y_valid, p_valid, tuned["threshold"])
    test_default = evaluate_with_threshold(y_test, p_test, 0.5)
    test_tuned = evaluate_with_threshold(y_test, p_test, tuned["threshold"])

    out = {
        "task": cfg.task_name,
        "train_file": train_file,
        "ratio": args.normal_to_phish_ratio,
        "target_fpr_on_valid": args.target_fpr,
        "chosen_threshold": tuned,
        "valid_metrics_tuned_threshold": valid_tuned,
        "test_metrics_default_threshold_0_5": test_default,
        "test_metrics_tuned_threshold": test_tuned,
        "artifacts": {"model_dir": str(model_path)},
    }

    metrics_path = task_dir / f"{cfg.task_name}_metrics_v3_imbalance{run_suffix}.json"
    metrics_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def parse_args():
    parser = argparse.ArgumentParser(description="Train KoELECTRA with imbalanced grouped v3 datasets")
    parser.add_argument("--task", choices=["all", "sms", "call"], default="all")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train-batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--normal-to-phish-ratio", type=int, default=5)
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--run-tag", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    selected = TASKS if args.task == "all" else [t for t in TASKS if t.task_name == args.task]
    all_results = []
    for cfg in selected:
        print(f"=== Start imbalance training: {cfg.task_name} ===")
        result = train_one_task(cfg, args)
        all_results.append(result)
        print(f"{cfg.task_name} done: tuned_test_acc={result['test_metrics_tuned_threshold']['accuracy']:.4f}, tuned_test_fpr={result['test_metrics_tuned_threshold']['fpr']:.4f}")

    run_suffix = f"_r{args.normal_to_phish_ratio}"
    if args.run_tag:
        run_suffix += f"_{args.run_tag}"
    summary_path = MODEL_DIR / f"training_summary_v3_grouped_koelectra_imbalance{run_suffix}.json"
    summary_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
