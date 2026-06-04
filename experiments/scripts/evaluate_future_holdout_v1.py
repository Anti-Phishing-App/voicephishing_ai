import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_CSV = ROOT / "csv" / "future_holdout" / "future_holdout_call_normal_v1.csv"
MODEL_DIR = ROOT / "model" / "call(KE)"
OUT_REPORT = ROOT / "model" / "future_holdout_eval_report_v1.json"

EXPERIMENTS = [
    {"name": "r5_ext_v1_noaug", "ratio": 5, "run_tag": "r5_ext_v1_noaug"},
    {"name": "r5_ext_v1_aug", "ratio": 5, "run_tag": "r5_ext_v1_aug"},
    {"name": "r10_ext_v1_noaug", "ratio": 10, "run_tag": "r10_ext_v1_noaug"},
    {"name": "r10_ext_v1_aug", "ratio": 10, "run_tag": "r10_ext_v1_aug"},
]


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
    if not HOLDOUT_CSV.exists():
        raise FileNotFoundError(f"Run build script first: {HOLDOUT_CSV}")

    df = pd.read_csv(HOLDOUT_CSV)
    df = df[df["task"].astype(str).str.lower() == "call"].copy().reset_index(drop=True)
    texts = df["text"].fillna("").astype(str).tolist()
    n = len(df)

    report = {
        "holdout_file": str(HOLDOUT_CSV),
        "rows": n,
        "label_scope": "normal_only_label_0",
        "primary_metric": "fpr_on_normals",
        "threshold_policy": "fixed_from_valid_target_fpr_0_01_no_retuning_on_holdout",
        "results": [],
    }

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
        fp = int(preds.sum())
        fpr = float(fp / max(1, n))

        report["results"].append(
            {
                "name": exp["name"],
                "threshold_from_valid": threshold,
                "false_positives": fp,
                "fpr_on_normals": fpr,
                "mean_phishing_prob": float(np.mean(probs)),
                "p95_phishing_prob": float(np.quantile(probs, 0.95)),
                "max_phishing_prob": float(np.max(probs)),
            }
        )

    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_REPORT}")


if __name__ == "__main__":
    main()
