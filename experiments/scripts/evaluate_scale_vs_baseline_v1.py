import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiment_metrics_utils_v1 import evaluate_with_threshold, fpr_on_normals_only
from ext_experiment_config_v1 import (
    CSV_DIR,
    FUTURE_HOLDOUT,
    HARD_NEGATIVE,
    MODEL_DIR,
    TARGET_FPR,
    TEST_REAL_CALL,
    VALID_CALL,
    run_suffix,
)

OUT = MODEL_DIR / "scale12000_vs_baseline_comparison_v1.json"
KE_DIR = MODEL_DIR / "call(KE)"
RF_DIR = MODEL_DIR / "call(RF)"
RATIO = 5

BASELINES = [
    {"name": "r5_ext_v1_noaug", "run_tag": "r5_ext_v1_noaug"},
    {"name": "r5_ext_v1_aug", "run_tag": "r5_ext_v1_aug"},
]
SCALED = [
    {"name": "r5_ext_v1_scale12000_noaug", "run_tag": "r5_ext_v1_scale12000_noaug", "train_file": "train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_noaug.csv"},
    {"name": "r5_ext_v1_scale12000_aug", "run_tag": "r5_ext_v1_scale12000_aug", "train_file": "train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_aug.csv"},
]


def read_labeled(path: Path, task: str | None = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if task and "task" in df.columns:
        df = df[df["task"].astype(str).str.lower() == task.lower()].copy()
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def rf_probs(model_path: Path, vec_path: Path, texts: list[str]) -> np.ndarray:
    import re

    clf = joblib.load(model_path)
    vec = joblib.load(vec_path)

    def preprocess(t: str) -> str:
        t = re.sub(r"http[s]?://\S+", "<URL>", str(t))
        return re.sub(r"\s+", " ", t).strip()

    return clf.predict_proba(vec.transform([preprocess(t) for t in texts]))[:, 1]


def ke_probs(model_dir: Path, texts: list[str]) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    probs = []
    for i in range(0, len(texts), 64):
        batch = texts[i : i + 64]
        enc = tok(batch, truncation=True, padding=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
            probs.append(torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy())
    return np.concatenate(probs)


def eval_one(name: str, run_tag: str, model_type: str, valid_df, test_df, hn_df, fh_texts) -> dict:
    suffix = run_suffix(RATIO, run_tag)
    if model_type == "rf":
        mp = RF_DIR / f"call_rf_model_v3_imbalance{suffix}.pkl"
        vp = RF_DIR / f"call_rf_vectorizer_v3_imbalance{suffix}.pkl"
        metrics_path = RF_DIR / f"call_rf_metrics_v3_imbalance{suffix}.json"
        if not mp.exists():
            return {"status": "missing", "path": str(mp)}
        p_valid = rf_probs(mp, vp, valid_df["text"].tolist())
        p_test = rf_probs(mp, vp, test_df["text"].tolist())
        p_hn = rf_probs(mp, vp, hn_df["text"].tolist())
        p_fh = rf_probs(mp, vp, fh_texts)
    else:
        md = KE_DIR / f"call_koelectra_model_v3_imbalance{suffix}"
        metrics_path = KE_DIR / f"call_metrics_v3_imbalance{suffix}.json"
        if not md.exists():
            return {"status": "missing", "path": str(md)}
        p_valid = ke_probs(md, valid_df["text"].tolist())
        p_test = ke_probs(md, test_df["text"].tolist())
        p_hn = ke_probs(md, hn_df["text"].tolist())
        p_fh = ke_probs(md, fh_texts)

    thr = float(json.loads(metrics_path.read_text(encoding="utf-8"))["chosen_threshold"]["threshold"])
    yv = valid_df["label"].to_numpy(int)
    yt = test_df["label"].to_numpy(int)
    yh = hn_df["label"].to_numpy(int)

    return {
        "status": "ok",
        "name": name,
        "model_type": model_type,
        "threshold": thr,
        "test_realistic": evaluate_with_threshold(yt, p_test, thr),
        "hard_negative": evaluate_with_threshold(yh, p_hn, thr),
        "future_holdout_normal": fpr_on_normals_only(p_fh, thr),
    }


def main():
    valid_df = read_labeled(CSV_DIR / VALID_CALL)
    test_df = read_labeled(CSV_DIR / TEST_REAL_CALL)
    hn_df = read_labeled(HARD_NEGATIVE, task="call")
    fh_texts = pd.read_csv(FUTURE_HOLDOUT)["text"].fillna("").astype(str).tolist()

    train_stats = {}
    for s in SCALED:
        df = pd.read_csv(CSV_DIR / s["train_file"])
        train_stats[s["name"]] = {
            "rows": len(df),
            "label_0": int((df["label"] == 0).sum()),
            "label_1": int((df["label"] == 1).sum()),
            "aug_true": int(df["is_augmented"].astype(str).str.lower().eq("true").sum()),
        }
    for b in BASELINES:
        fname = f"train_phone_v3_grouped_imbalance_{b['run_tag']}.csv"
        df = pd.read_csv(CSV_DIR / fname)
        train_stats[b["name"]] = {
            "rows": len(df),
            "label_0": int((df["label"] == 0).sum()),
            "label_1": int((df["label"] == 1).sum()),
            "aug_true": int(df["is_augmented"].astype(str).str.lower().eq("true").sum()),
        }

    results = {"train_stats": train_stats, "comparisons": []}
    all_exps = BASELINES + SCALED
    for exp in all_exps:
        block = {"experiment": exp["name"], "models": {}}
        for mt in ("koelectra", "rf"):
            block["models"][mt] = eval_one(exp["name"], exp["run_tag"], mt, valid_df, test_df, hn_df, fh_texts)
        results["comparisons"].append(block)

    OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT}")


if __name__ == "__main__":
    main()
