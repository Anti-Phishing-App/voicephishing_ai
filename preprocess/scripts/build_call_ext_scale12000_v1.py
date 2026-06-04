"""
Scale r5 ext_v1 train sets to ~12,000 rows while preserving:
- normal:phishing ratio (vs ext_v1_aug reference)
- augmentation ratio (aug version only)
- same external / phish source pools and exclusion rules
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from build_call_ext_experiment_sets_v1 import (
    SEED,
    SIM_THRESHOLD,
    load_eval_unique_texts,
    mark_near_overlap,
    norm_text,
    read_text_df,
    ratio_report,
)

CSV_DIR = Path(__file__).resolve().parent
TARGET_ROWS = 12000
REF_NOAUG = CSV_DIR / "train_phone_v3_grouped_imbalance_r5_ext_v1_noaug.csv"
REF_AUG = CSV_DIR / "train_phone_v3_grouped_imbalance_r5_ext_v1_aug.csv"
FILTERED_EXT = CSV_DIR / "external_phone_normal_candidates_noevaloverlap_v1.csv"
GROUPED = CSV_DIR / "train_phone_v3_grouped.csv"

OUT_NOAUG = CSV_DIR / "train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_noaug.csv"
OUT_AUG = CSV_DIR / "train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_aug.csv"
OUT_REPORT = CSV_DIR / "external_call_scale12000_build_report_v1.json"


def target_counts(ref_df: pd.DataFrame, target_rows: int) -> dict:
    n = len(ref_df)
    l0 = int((ref_df["label"] == 0).sum())
    l1 = int((ref_df["label"] == 1).sum())
    aug = int(ref_df["is_augmented"].astype(str).str.lower().eq("true").sum()) if "is_augmented" in ref_df.columns else 0
    scale = target_rows / n
    return {
        "label_0": int(round(l0 * scale)),
        "label_1": int(round(l1 * scale)),
        "aug_true": int(round(aug * scale)),
    }


def sample_external_normal(need: int, forbidden: set[str]) -> pd.DataFrame:
    ext = pd.read_csv(FILTERED_EXT)
    ext["text"] = ext["text"].fillna("").astype(str).map(norm_text)
    cand = ext[~ext["text"].isin(forbidden)].drop_duplicates(subset=["text"]).reset_index(drop=True)
    n = min(need, len(cand))
    if n <= 0:
        return cand.iloc[0:0].copy()
    return cand.sample(n=n, random_state=SEED + 12000, replace=False).copy()


def sample_extra_phish(need_total: int, need_aug: int, forbidden: set[str]) -> pd.DataFrame:
    grouped = read_text_df(GROUPED)
    phish = grouped[grouped["label"] == 1].copy()
    phish = phish[~phish["text"].isin(forbidden)].drop_duplicates(subset=["text"]).reset_index(drop=True)
    if "is_augmented" not in phish.columns:
        phish["is_augmented"] = False

    aug_pool = phish[phish["is_augmented"].astype(str).str.lower().eq("true")].copy()
    raw_pool = phish[~phish["is_augmented"].astype(str).str.lower().eq("true")].copy()

    need_aug = min(need_aug, need_total, len(aug_pool))
    need_raw = min(need_total - need_aug, len(raw_pool))

    parts = []
    if need_aug > 0:
        parts.append(aug_pool.sample(n=need_aug, random_state=SEED + 12001, replace=False))
    if need_raw > 0:
        parts.append(raw_pool.sample(n=need_raw, random_state=SEED + 12002, replace=False))
    if not parts:
        return phish.iloc[0:0].copy()
    return pd.concat(parts, ignore_index=True)


def build_scaled(base_path: Path, ref_aug: bool, targets: dict) -> pd.DataFrame:
    base = pd.read_csv(base_path)
    base["text"] = base["text"].fillna("").astype(str).map(norm_text)
    forbidden = set(base["text"].tolist())

    cur_l0 = int((base["label"] == 0).sum())
    cur_l1 = int((base["label"] == 1).sum())
    cur_aug = int(base["is_augmented"].astype(str).str.lower().eq("true").sum()) if "is_augmented" in base.columns else 0

    need_n0 = max(0, targets["label_0"] - cur_l0)
    need_n1 = max(0, targets["label_1"] - cur_l1)
    need_aug = max(0, targets["aug_true"] - cur_aug) if ref_aug else 0
    need_raw_phish = max(0, need_n1 - need_aug)

    add_norm = sample_external_normal(need_n0, forbidden)
    forbidden |= set(add_norm["text"].tolist()) if len(add_norm) else set()

    add_phish = sample_extra_phish(need_raw_phish + need_aug, need_aug, forbidden)

    rows = []
    if len(add_norm):
        for i, r in add_norm.iterrows():
            rows.append(
                {
                    "text": r["text"],
                    "label": 0,
                    "source_id": f"external_callcenter_scale_{len(rows):06d}",
                    "is_augmented": False,
                    "mapped_cosine_distance": None,
                }
            )
    if len(add_phish):
        for _, r in add_phish.iterrows():
            rows.append(
                {
                    "text": r["text"],
                    "label": 1,
                    "source_id": r.get("source_id", f"phish_scale_{len(rows):06d}"),
                    "is_augmented": bool(r.get("is_augmented", False)),
                    "mapped_cosine_distance": r.get("mapped_cosine_distance"),
                }
            )

    add_df = pd.DataFrame(rows)
    out = pd.concat([base, add_df], ignore_index=True).sample(frac=1.0, random_state=SEED + 12003).reset_index(drop=True)

    # exact row target: trim or warn
    if len(out) > TARGET_ROWS:
        out = out.sample(n=TARGET_ROWS, random_state=SEED + 12004).reset_index(drop=True)
    return out


def main():
    ref_aug_df = pd.read_csv(REF_AUG)
    targets = target_counts(ref_aug_df, TARGET_ROWS)
    # ensure sum = TARGET_ROWS
    targets["label_1"] = TARGET_ROWS - targets["label_0"]

    noaug = build_scaled(REF_NOAUG, ref_aug=False, targets={**targets, "aug_true": 0})
    aug = build_scaled(REF_AUG, ref_aug=True, targets=targets)

    noaug.to_csv(OUT_NOAUG, index=False, encoding="utf-8-sig")
    aug.to_csv(OUT_AUG, index=False, encoding="utf-8-sig")

    report = {
        "target_rows": TARGET_ROWS,
        "reference_file": str(REF_AUG),
        "reference_stats": ratio_report(ref_aug_df),
        "target_counts": targets,
        "outputs": {
            "scale12000_noaug": {"file": str(OUT_NOAUG), **ratio_report(noaug)},
            "scale12000_aug": {"file": str(OUT_AUG), **ratio_report(aug)},
        },
        "baseline_v1_aug": ratio_report(ref_aug_df),
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_NOAUG} ({len(noaug)} rows)")
    print(f"saved: {OUT_AUG} ({len(aug)} rows)")
    print(f"saved: {OUT_REPORT}")


if __name__ == "__main__":
    main()
