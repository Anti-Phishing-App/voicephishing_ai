import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiment_metrics_utils_v1 import evaluate_with_threshold, fpr_on_normals_only
from ext_experiment_config_v1 import (
    EXPERIMENTS,
    FUTURE_HOLDOUT,
    HARD_NEGATIVE,
    MODEL_DIR,
    TARGET_FPR,
    TEST_REAL_CALL,
    VALID_CALL,
    CSV_DIR,
    run_suffix,
)


OUT_REPORT = MODEL_DIR / "rf_ke_fair_comparison_report_v1.json"
KE_DIR = MODEL_DIR / "call(KE)"
RF_DIR = MODEL_DIR / "call(RF)"


def read_labeled(path: Path, task: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if task and "task" in df.columns:
        df = df[df["task"].astype(str).str.lower() == task.lower()].copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def rf_probs(model_path: Path, vec_path: Path, texts: list[str]) -> np.ndarray:
    clf = joblib.load(model_path)
    vec = joblib.load(vec_path)
    import re

    def preprocess(t: str) -> str:
        t = re.sub(r"http[s]?://\S+", "<URL>", str(t))
        return re.sub(r"\s+", " ", t).strip()

    x = vec.transform([preprocess(t) for t in texts])
    return clf.predict_proba(x)[:, 1]


def ke_probs(model_dir: Path, texts: list[str], batch_size: int = 64) -> np.ndarray:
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
            probs.append(torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
    return np.concatenate(probs) if probs else np.array([])


def load_threshold_from_metrics(metrics_path: Path) -> float | None:
    if not metrics_path.exists():
        return None
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return float(data["chosen_threshold"]["threshold"])


def eval_model(
    model_type: str,
    exp: dict,
    valid_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hn_df: pd.DataFrame,
    fh_df: pd.DataFrame,
) -> dict:
    suffix = run_suffix(exp["ratio"], exp["run_tag"])
    texts_valid = valid_df["text"].tolist()
    y_valid = valid_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)
    y_hn = hn_df["label"].to_numpy(dtype=int)

    if model_type == "rf":
        model_path = RF_DIR / f"call_rf_model_v3_imbalance{suffix}.pkl"
        vec_path = RF_DIR / f"call_rf_vectorizer_v3_imbalance{suffix}.pkl"
        metrics_path = RF_DIR / f"call_rf_metrics_v3_imbalance{suffix}.json"
        if not model_path.exists():
            return {"status": "missing_artifact", "model_path": str(model_path)}
        p_valid = rf_probs(model_path, vec_path, texts_valid)
        p_test = rf_probs(model_path, vec_path, test_df["text"].tolist())
        p_hn = rf_probs(model_path, vec_path, hn_df["text"].tolist())
        p_fh = rf_probs(model_path, vec_path, fh_df["text"].tolist())
    else:
        model_dir = KE_DIR / f"call_koelectra_model_v3_imbalance{suffix}"
        metrics_path = KE_DIR / f"call_metrics_v3_imbalance{suffix}.json"
        if not model_dir.exists():
            return {"status": "missing_artifact", "model_dir": str(model_dir)}
        p_valid = ke_probs(model_dir, texts_valid)
        p_test = ke_probs(model_dir, test_df["text"].tolist())
        p_hn = ke_probs(model_dir, hn_df["text"].tolist())
        p_fh = ke_probs(model_dir, fh_df["text"].tolist())

    threshold = load_threshold_from_metrics(metrics_path)
    if threshold is None:
        from experiment_metrics_utils_v1 import pick_threshold_by_fpr

        threshold = pick_threshold_by_fpr(y_valid, p_valid, TARGET_FPR)["threshold"]

    return {
        "status": "ok",
        "experiment": exp["name"],
        "model_type": model_type,
        "threshold_from_valid": threshold,
        "metrics_path": str(metrics_path),
        "test_realistic": evaluate_with_threshold(y_test, p_test, threshold),
        "hard_negative": evaluate_with_threshold(y_hn, p_hn, threshold),
        "future_holdout_normal": fpr_on_normals_only(p_fh, threshold),
    }


def main():
    valid_df = read_labeled(CSV_DIR / VALID_CALL)
    test_df = read_labeled(CSV_DIR / TEST_REAL_CALL)
    hn_df = read_labeled(HARD_NEGATIVE, task="call")
    fh_df = pd.read_csv(FUTURE_HOLDOUT)
    fh_df["text"] = fh_df["text"].fillna("").astype(str)

    report = {
        "comparison_policy": {
            "same_train_csv_per_experiment": True,
            "threshold_policy": f"valid target_fpr={TARGET_FPR}, fixed on all eval sets",
            "eval_sets": {
                "test_realistic": str(CSV_DIR / TEST_REAL_CALL),
                "hard_negative_call": str(HARD_NEGATIVE),
                "future_holdout_normal": str(FUTURE_HOLDOUT),
            },
        },
        "experiments": [],
    }

    for exp in EXPERIMENTS:
        block = {"name": exp["name"], "train_file": exp["train_file"], "models": {}}
        for mt in ("rf", "koelectra"):
            block["models"][mt] = eval_model(mt, exp, valid_df, test_df, hn_df, fh_df)
        report["experiments"].append(block)

    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_REPORT}")


if __name__ == "__main__":
    main()
