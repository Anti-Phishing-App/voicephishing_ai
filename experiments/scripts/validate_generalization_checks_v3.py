import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score
from sklearn.neighbors import NearestNeighbors
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT_DIR / "csv"
MODEL_DIR = ROOT_DIR / "model"
SIMILARITY_THRESHOLD = 0.90


@dataclass
class TaskConfig:
    task: str
    train_file: str
    test_real_v3_file: str
    external_real_file: str
    model_dir: str


TASKS = [
    TaskConfig(
        task="sms",
        train_file="train_sms_v3_grouped.csv",
        test_real_v3_file="test_sms_realistic_v3_grouped.csv",
        external_real_file="test_sms_realistic_v2.csv",
        model_dir="sms(KE)/sms_koelectra_model_v3",
    ),
    TaskConfig(
        task="call",
        train_file="train_phone_v3_grouped.csv",
        test_real_v3_file="test_phone_realistic_v3_grouped.csv",
        external_real_file="test_phone_realistic_v2.csv",
        model_dir="call(KE)/call_koelectra_model_v3",
    ),
]


def normalize_text_series(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.split().str.join(" ")


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    if (tn + fp) == 0:
        return 0.0
    return float(fp / (tn + fp))


def predict_probs_and_labels(model, tokenizer, texts: list[str], device: torch.device):
    enc = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    return probs, preds


def evaluate_split(model, tokenizer, df: pd.DataFrame, device: torch.device) -> dict:
    texts = df["text"].tolist()
    y_true = df["label"].to_numpy(dtype=int)
    probs, preds = predict_probs_and_labels(model, tokenizer, texts, device)
    return {
        "rows": int(len(df)),
        "accuracy": float(accuracy_score(y_true, preds)),
        "auc": float(roc_auc_score(y_true, probs)),
        "fpr": compute_fpr(y_true, preds),
    }


def nearest_similarity_mask(train_texts: list[str], test_texts: list[str], threshold: float):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    x_train = vectorizer.fit_transform(train_texts)
    x_test = vectorizer.transform(test_texts)
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    nn.fit(x_train)
    distances, _ = nn.kneighbors(x_test, return_distance=True)
    similarity = 1.0 - distances[:, 0]
    keep_mask = similarity < threshold
    return keep_mask, similarity


def run_task(cfg: TaskConfig, device: torch.device) -> dict:
    train_df = pd.read_csv(CSV_DIR / cfg.train_file)
    test_real_v3_df = pd.read_csv(CSV_DIR / cfg.test_real_v3_file)
    external_df = pd.read_csv(CSV_DIR / cfg.external_real_file)

    for df in (train_df, test_real_v3_df, external_df):
        df["text"] = normalize_text_series(df["text"])
        df["label"] = df["label"].astype(int)

    model_path = MODEL_DIR / cfg.model_dir
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)
    model.eval()

    baseline_metrics = evaluate_split(model, tokenizer, test_real_v3_df, device)
    keep_mask, similarity = nearest_similarity_mask(
        train_df["text"].tolist(), test_real_v3_df["text"].tolist(), SIMILARITY_THRESHOLD
    )
    filtered_df = test_real_v3_df[keep_mask].reset_index(drop=True)
    filtered_metrics = evaluate_split(model, tokenizer, filtered_df, device)
    external_metrics = evaluate_split(model, tokenizer, external_df, device)

    return {
        "task": cfg.task,
        "model_dir": str(model_path),
        "validation_1_near_duplicate_filter": {
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "total_rows": int(len(test_real_v3_df)),
            "rows_kept": int(keep_mask.sum()),
            "rows_removed": int((~keep_mask).sum()),
            "removed_ratio": float((~keep_mask).sum() / len(test_real_v3_df)),
            "nearest_similarity_stats": {
                "mean": float(np.mean(similarity)),
                "p95": float(np.quantile(similarity, 0.95)),
                "max": float(np.max(similarity)),
            },
            "baseline_metrics_on_v3_realistic": baseline_metrics,
            "filtered_metrics_on_v3_realistic": filtered_metrics,
        },
        "validation_2_external_holdout": {
            "external_file": cfg.external_real_file,
            "metrics": external_metrics,
        },
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    results = [run_task(cfg, device) for cfg in TASKS]
    out_path = MODEL_DIR / "generalization_checks_v3.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
