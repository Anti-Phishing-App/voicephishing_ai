import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "csv"
MODEL_DIR = ROOT / "model"
OUT_PATH = ROOT / "model" / "test" / "hard_negative_eval.csv"
REPORT_PATH = ROOT / "model" / "test" / "hard_negative_eval_build_report.json"
SIMILARITY_BLOCK_THRESHOLD = 0.9


@dataclass
class TaskConfig:
    task: str
    train_file: str
    candidate_files: list[str]
    model_dir: str
    hard_negative_target: int
    control_positive_target: int


TASKS = [
    TaskConfig(
        task="sms",
        train_file="train_sms_v3_grouped.csv",
        candidate_files=[
            "valid_sms_realistic_v3_grouped.csv",
            "test_sms_realistic_v3_grouped.csv",
            "test_sms_realistic_v2.csv",
            "test_sms.csv",
        ],
        model_dir="sms(KE)/sms_koelectra_model_v3",
        hard_negative_target=500,
        control_positive_target=150,
    ),
    TaskConfig(
        task="call",
        train_file="train_phone_v3_grouped.csv",
        candidate_files=[
            "valid_phone_realistic_v3_grouped.csv",
            "test_phone_realistic_v3_grouped.csv",
            "test_phone_realistic_v2.csv",
            "test_phone.csv",
        ],
        model_dir="call(KE)/call_koelectra_model_v3",
        hard_negative_target=1000,
        control_positive_target=250,
    ),
]


def norm_text(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.split().str.join(" ")


def score_probs(texts: list[str], model_dir: Path) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()

    out = []
    batch_size = 64
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        enc = tokenizer(chunk, truncation=True, padding=True, max_length=128, return_tensors="pt")
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            probs = torch.softmax(model(**enc).logits, dim=-1)[:, 1].detach().cpu().numpy()
        out.extend(probs.tolist())
    return np.array(out, dtype=float)


def remove_near_duplicates_to_train(train_texts: list[str], candidate_df: pd.DataFrame, threshold: float):
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    x_train = vectorizer.fit_transform(train_texts)
    x_cand = vectorizer.transform(candidate_df["text"].tolist())
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    nn.fit(x_train)
    dists, _ = nn.kneighbors(x_cand, return_distance=True)
    sims = 1.0 - dists[:, 0]
    keep = sims < threshold
    out = candidate_df[keep].copy().reset_index(drop=True)
    out["nearest_train_similarity"] = sims[keep]
    return out, int((~keep).sum())


def build_task(cfg: TaskConfig):
    train_df = pd.read_csv(CSV_DIR / cfg.train_file)
    train_df["text"] = norm_text(train_df["text"])

    frames = []
    for fname in cfg.candidate_files:
        df = pd.read_csv(CSV_DIR / fname)
        if "text" not in df.columns or "label" not in df.columns:
            continue
        x = df[["text", "label"]].copy()
        x["source_file"] = fname
        frames.append(x)

    cand = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["text"]).reset_index(drop=True)
    cand["text"] = norm_text(cand["text"])
    cand["label"] = cand["label"].astype(int)

    filtered, removed_count = remove_near_duplicates_to_train(
        train_df["text"].tolist(), cand, SIMILARITY_BLOCK_THRESHOLD
    )
    probs = score_probs(filtered["text"].tolist(), MODEL_DIR / cfg.model_dir)
    filtered["prob_phish"] = probs

    neg_pool = filtered[filtered["label"] == 0].sort_values("prob_phish", ascending=False).copy()
    pos_pool = filtered[filtered["label"] == 1].copy()

    hard_neg = neg_pool.head(min(cfg.hard_negative_target, len(neg_pool))).copy()
    hard_neg["split"] = "hard_negative"
    hard_neg["notes"] = "top_risky_normal_by_model_score"

    control_pos = pos_pool.sample(
        n=min(cfg.control_positive_target, len(pos_pool)),
        random_state=42,
        replace=False,
    ).copy()
    control_pos["split"] = "control_positive"
    control_pos["notes"] = "positive_control_from_realistic_pool"

    out = pd.concat([hard_neg, control_pos], ignore_index=True).drop_duplicates(subset=["text"]).reset_index(drop=True)
    out["task"] = cfg.task
    out = out[["text", "label", "split", "notes", "task"]]

    report = {
        "task": cfg.task,
        "train_file": cfg.train_file,
        "candidate_files": cfg.candidate_files,
        "candidate_total": int(len(cand)),
        "removed_by_similarity_to_train": int(removed_count),
        "remaining_after_similarity_filter": int(len(filtered)),
        "hard_negative_target": cfg.hard_negative_target,
        "hard_negative_selected": int((out["split"] == "hard_negative").sum()),
        "control_positive_target": cfg.control_positive_target,
        "control_positive_selected": int((out["split"] == "control_positive").sum()),
    }
    return out, report


def main():
    all_parts = []
    reports = []
    for cfg in TASKS:
        part, rep = build_task(cfg)
        all_parts.append(part)
        reports.append(rep)

    final_df = pd.concat(all_parts, ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "output_csv": str(OUT_PATH),
        "rows_total": int(len(final_df)),
        "sms_rows": int((final_df["task"] == "sms").sum()),
        "call_rows": int((final_df["task"] == "call").sum()),
        "sms_hard_negative": int(((final_df["task"] == "sms") & (final_df["split"] == "hard_negative")).sum()),
        "call_hard_negative": int(((final_df["task"] == "call") & (final_df["split"] == "hard_negative")).sum()),
        "similarity_threshold": SIMILARITY_BLOCK_THRESHOLD,
        "tasks": reports,
    }
    REPORT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_PATH}")
    print(f"saved: {REPORT_PATH}")


if __name__ == "__main__":
    main()
