import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model" / "call(KE)"
TEST_FILE = ROOT / "model" / "test" / "hard_negative_eval.csv"
OUT_FILE = ROOT / "model" / "call_hard_negative_experiment_report_v1.json"


EXPERIMENTS = [
    {"name": "r5_ext_v1_noaug", "ratio": 5, "run_tag": "r5_ext_v1_noaug"},
    {"name": "r5_ext_v1_aug", "ratio": 5, "run_tag": "r5_ext_v1_aug"},
    {"name": "r10_ext_v1_noaug", "ratio": 10, "run_tag": "r10_ext_v1_noaug"},
    {"name": "r10_ext_v1_aug", "ratio": 10, "run_tag": "r10_ext_v1_aug"},
]


def fpr_tpr(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(1, tn + fp))
    tpr = float(tp / max(1, tp + fn))
    return fpr, tpr


def get_probs(model_dir: Path, texts: list[str], batch_size: int = 64) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    probs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
        probs.append(p)
    return np.concatenate(probs) if probs else np.array([])


def main():
    df = pd.read_csv(TEST_FILE)
    df = df[df["task"].astype(str).str.lower() == "call"].copy().reset_index(drop=True)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    y = df["label"].to_numpy(dtype=int)
    texts = df["text"].tolist()

    report = {"dataset_rows": int(len(df)), "results": []}
    for exp in EXPERIMENTS:
        suffix = f"_r{exp['ratio']}_{exp['run_tag']}"
        model_path = MODEL_DIR / f"call_koelectra_model_v3_imbalance{suffix}"
        metrics_path = MODEL_DIR / f"call_metrics_v3_imbalance{suffix}.json"
        if not model_path.exists() or not metrics_path.exists():
            report["results"].append(
                {
                    "name": exp["name"],
                    "status": "missing_artifact",
                    "model_path": str(model_path),
                    "metrics_path": str(metrics_path),
                }
            )
            continue

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        threshold = float(metrics["chosen_threshold"]["threshold"])
        probs = get_probs(model_path, texts)
        preds = (probs >= threshold).astype(int)
        fpr, tpr = fpr_tpr(y, preds)
        report["results"].append(
            {
                "name": exp["name"],
                "threshold_from_valid_target_fpr": threshold,
                "hard_negative_fpr": fpr,
                "hard_negative_tpr": tpr,
            }
        )

    OUT_FILE.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_FILE}")


if __name__ == "__main__":
    main()
