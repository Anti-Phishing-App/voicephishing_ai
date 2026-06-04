import json
import re
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, auc, classification_report, confusion_matrix, roc_curve


SEED = 42
ROOT_DIR = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT_DIR / "csv"
MODEL_DIR = ROOT_DIR / "model"
WEIGHTS_PATH = CSV_DIR / "500_가중치.csv"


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

    vocab = [str(w).strip() for w in vocab_df[word_col].tolist() if str(w).strip() and str(w).strip() not in noise_words]
    return sorted(set(vocab))


def plot_and_save(y_true, y_pred, y_prob, title_prefix, cmap, roc_color, output_path: Path):
    plt.rcdefaults()
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        xticklabels=["Normal", "Phishing"],
        yticklabels=["Normal", "Phishing"],
    )
    plt.title(f"{title_prefix} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.subplot(1, 2, 2)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=roc_color, lw=2, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.title(f"{title_prefix} ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return roc_auc


def train_task(task_name: str, folder: str, train_file: str, test_real_file: str, test_bal_file: str, cmap: str, roc_color: str):
    out_dir = MODEL_DIR / folder
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = read_df(CSV_DIR / train_file)
    test_real_df = read_df(CSV_DIR / test_real_file)
    test_bal_df = read_df(CSV_DIR / test_bal_file)

    vocab = load_vocab()
    vectorizer = TfidfVectorizer(vocabulary=vocab)
    x_train = vectorizer.fit_transform(train_df["text"])
    y_train = train_df["label"]

    clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    clf.fit(x_train, y_train)

    def evaluate(df: pd.DataFrame):
        x = vectorizer.transform(df["text"])
        y = df["label"]
        pred = clf.predict(x)
        prob = clf.predict_proba(x)[:, 1]
        return float(accuracy_score(y, pred)), classification_report(y, pred, digits=4), pred, prob

    test_real_acc, test_real_report, test_real_pred, test_real_prob = evaluate(test_real_df)
    test_bal_acc, test_bal_report, _, _ = evaluate(test_bal_df)

    image_path = out_dir / f"{task_name}_rf_performance_v3.png"
    roc_auc = plot_and_save(
        test_real_df["label"].tolist(),
        test_real_pred,
        test_real_prob,
        f"RF {task_name.upper()}",
        cmap,
        roc_color,
        image_path,
    )

    model_path = out_dir / f"{task_name}_rf_model_v3.pkl"
    vec_path = out_dir / f"{task_name}_rf_vectorizer_v3.pkl"
    joblib.dump(clf, model_path)
    joblib.dump(vectorizer, vec_path)

    result = {
        "task": task_name,
        "metrics": {
            "test_realistic_accuracy": test_real_acc,
            "test_balanced_accuracy": test_bal_acc,
            "test_realistic_roc_auc": float(roc_auc),
        },
        "artifacts": {
            "model_file": str(model_path),
            "vectorizer_file": str(vec_path),
            "plot_image": str(image_path),
        },
        "reports": {
            "test_realistic_classification_report": test_real_report,
            "test_balanced_classification_report": test_bal_report,
        },
    }

    (out_dir / f"{task_name}_rf_metrics_v3.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main():
    results = []
    results.append(
        train_task(
            task_name="sms",
            folder="sms(RF)",
            train_file="train_sms_v3_grouped.csv",
            test_real_file="test_sms_realistic_v3_grouped.csv",
            test_bal_file="test_sms_balanced_v3_grouped.csv",
            cmap="Blues",
            roc_color="darkblue",
        )
    )
    results.append(
        train_task(
            task_name="call",
            folder="call(RF)",
            train_file="train_phone_v3_grouped.csv",
            test_real_file="test_phone_realistic_v3_grouped.csv",
            test_bal_file="test_phone_balanced_v3_grouped.csv",
            cmap="Greens",
            roc_color="darkgreen",
        )
    )

    summary = MODEL_DIR / "training_summary_v3_grouped_rf.json"
    summary.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {summary}")


if __name__ == "__main__":
    main()
