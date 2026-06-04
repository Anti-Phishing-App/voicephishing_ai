import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

from experiment_metrics_utils_v1 import evaluate_with_threshold, pick_threshold_by_fpr
from ext_experiment_config_v1 import (
    CSV_DIR,
    EXPERIMENTS,
    MODEL_DIR,
    SEED,
    TARGET_FPR,
    TEST_REAL_CALL,
    VALID_CALL,
    run_suffix,
)


WEIGHTS_PATH = CSV_DIR / "500_가중치.csv"
RF_DIR = MODEL_DIR / "call(RF)"


def preprocess_text(text: str) -> str:
    text = re.sub(r"http[s]?://\S+", "<URL>", str(text))
    text = re.sub(r"\s+", " ", text).strip()
    return text


def read_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").apply(preprocess_text)
    df["label"] = df["label"].astype(int)
    return df


def load_vocab() -> list[str]:
    weights = pd.read_csv(WEIGHTS_PATH, encoding="utf-8-sig")
    cols = list(weights.columns)
    word_col = cols[0]
    pos_col = cols[1] if len(cols) > 1 else None
    noise_words = {
        "진짜", "근데", "너무", "많이", "우리", "그냥", "이제", "그거", "요즘", "그러니까",
        "키키", "ㅠㅠ", "ㅋㅋ", "나도", "나는", "그건", "그래서", "그렇게", "같이", "무슨",
        "그게", "보고", "한번", "거지", "사람", "어떻게", "지금", "어디",
    }
    if pos_col is not None:
        vocab_df = weights[weights[pos_col].astype(str).str.lower().str.contains("noun", na=False)]
    else:
        vocab_df = weights
    vocab = [
        str(w).strip()
        for w in vocab_df[word_col].tolist()
        if str(w).strip() and str(w).strip() not in noise_words
    ]
    return sorted(set(vocab))


def train_one(exp: dict) -> dict:
    suffix = run_suffix(exp["ratio"], exp["run_tag"])
    train_df = read_df(CSV_DIR / exp["train_file"])
    valid_df = read_df(CSV_DIR / VALID_CALL)
    test_df = read_df(CSV_DIR / TEST_REAL_CALL)

    vocab = load_vocab()
    vectorizer = TfidfVectorizer(vocabulary=vocab)
    x_train = vectorizer.fit_transform(train_df["text"])
    clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    clf.fit(x_train, train_df["label"])

    def probs(df: pd.DataFrame):
        return clf.predict_proba(vectorizer.transform(df["text"]))[:, 1]

    y_valid = valid_df["label"].to_numpy(dtype=int)
    y_test = test_df["label"].to_numpy(dtype=int)
    p_valid = probs(valid_df)
    p_test = probs(test_df)

    tuned = pick_threshold_by_fpr(y_valid, p_valid, TARGET_FPR)
    valid_tuned = evaluate_with_threshold(y_valid, p_valid, tuned["threshold"])
    test_tuned = evaluate_with_threshold(y_test, p_test, tuned["threshold"])

    model_path = RF_DIR / f"call_rf_model_v3_imbalance{suffix}.pkl"
    vec_path = RF_DIR / f"call_rf_vectorizer_v3_imbalance{suffix}.pkl"
    metrics_path = RF_DIR / f"call_rf_metrics_v3_imbalance{suffix}.json"

    joblib.dump(clf, model_path)
    joblib.dump(vectorizer, vec_path)

    out = {
        "model_type": "random_forest",
        "task": "call",
        "experiment": exp["name"],
        "train_file": exp["train_file"],
        "ratio": exp["ratio"],
        "target_fpr_on_valid": TARGET_FPR,
        "chosen_threshold": tuned,
        "valid_metrics_tuned_threshold": valid_tuned,
        "test_metrics_tuned_threshold": test_tuned,
        "artifacts": {"model_file": str(model_path), "vectorizer_file": str(vec_path)},
    }
    metrics_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"{exp['name']}: test_fpr={test_tuned['fpr']:.4f}, test_tpr={test_tuned['tpr']:.4f}, thr={tuned['threshold']:.2f}"
    )
    return out


def main():
    RF_DIR.mkdir(parents=True, exist_ok=True)
    results = [train_one(exp) for exp in EXPERIMENTS]
    summary = MODEL_DIR / "training_summary_v3_grouped_rf_ext_experiments_v1.json"
    summary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {summary}")


if __name__ == "__main__":
    main()
