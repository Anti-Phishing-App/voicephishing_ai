"""Shared threshold tuning and metric helpers for fair RF/KE comparison."""

import numpy as np
from sklearn.metrics import accuracy_score, auc, confusion_matrix, roc_curve


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    return float(fp / max(1, tn + fp))


def compute_tpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    _, _, fn, tp = cm.ravel()
    return float(tp / max(1, tp + fn))


def pick_threshold_by_fpr(y_true: np.ndarray, y_prob: np.ndarray, target_fpr: float) -> dict:
    best = None
    for thr in np.linspace(0.01, 0.99, 99):
        pred = (y_prob >= thr).astype(int)
        fpr = compute_fpr(y_true, pred)
        tpr = compute_tpr(y_true, pred)
        candidate = {"threshold": float(thr), "fpr": float(fpr), "tpr": tpr}
        if fpr <= target_fpr:
            if best is None or candidate["tpr"] > best["tpr"] or (
                candidate["tpr"] == best["tpr"] and candidate["fpr"] < best["fpr"]
            ):
                best = candidate
    if best is None:
        all_candidates = []
        for thr in np.linspace(0.01, 0.99, 99):
            pred = (y_prob >= thr).astype(int)
            all_candidates.append(
                {
                    "threshold": float(thr),
                    "fpr": compute_fpr(y_true, pred),
                    "tpr": compute_tpr(y_true, pred),
                }
            )
        best = sorted(all_candidates, key=lambda x: (x["fpr"], -x["tpr"]))[0]
    return best


def evaluate_with_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    pred = (y_prob >= threshold).astype(int)
    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_prob)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "auc": float(auc(fpr_curve, tpr_curve)),
        "fpr": compute_fpr(y_true, pred),
        "tpr": compute_tpr(y_true, pred),
        "threshold": float(threshold),
        "rows": int(len(y_true)),
    }


def fpr_on_normals_only(y_prob: np.ndarray, threshold: float) -> dict:
    pred = (y_prob >= threshold).astype(int)
    n = len(y_prob)
    fp = int(pred.sum())
    return {
        "rows": n,
        "false_positives": fp,
        "fpr_on_normals": float(fp / max(1, n)),
        "mean_phishing_prob": float(np.mean(y_prob)),
        "p95_phishing_prob": float(np.quantile(y_prob, 0.95)),
        "max_phishing_prob": float(np.max(y_prob)) if n else 0.0,
    }
