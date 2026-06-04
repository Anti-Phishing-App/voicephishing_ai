import json
import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors


SEED = 42
BASE_DIR = Path(__file__).resolve().parent


def normalize_text(value: str) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return " ".join(text.split())


def load_clean(path: Path, label: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "text" not in df.columns:
        raise ValueError(f"{path.name} 파일에 text 컬럼이 없습니다.")
    df["text"] = df["text"].apply(normalize_text)
    df = df[df["text"].str.len() > 0].copy()
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["label"] = label
    return df[["text", "label"]]


def attach_source_ids(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = df.copy()
    out["source_id"] = [f"{prefix}_{i:06d}" for i in range(len(out))]
    out["is_augmented"] = False
    return out


def map_aug_to_raw_sources(raw_df: pd.DataFrame, aug_df: pd.DataFrame) -> pd.DataFrame:
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    raw_x = vectorizer.fit_transform(raw_df["text"].tolist())
    aug_x = vectorizer.transform(aug_df["text"].tolist())
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute")
    nn.fit(raw_x)
    distances, indices = nn.kneighbors(aug_x, return_distance=True)
    mapped = aug_df.copy()
    mapped["source_id"] = raw_df.iloc[indices[:, 0]]["source_id"].values
    mapped["mapped_cosine_distance"] = distances[:, 0]
    mapped["is_augmented"] = True
    return mapped


def group_split_70_15_15(df: pd.DataFrame):
    splitter1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    train_idx, hold_idx = next(splitter1.split(df, groups=df["source_id"]))
    train_df = df.iloc[train_idx].copy()
    hold_df = df.iloc[hold_idx].copy()
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    valid_rel_idx, test_rel_idx = next(splitter2.split(hold_df, groups=hold_df["source_id"]))
    valid_df = hold_df.iloc[valid_rel_idx].copy()
    test_df = hold_df.iloc[test_rel_idx].copy()
    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True), test_df.reset_index(drop=True)


def make_imbalanced_train(
    train_normal: pd.DataFrame,
    train_phish_raw: pd.DataFrame,
    train_phish_aug: pd.DataFrame,
    normal_to_phish_ratio: int,
) -> pd.DataFrame:
    target_phish = max(1, len(train_normal) // normal_to_phish_ratio)
    raw_texts = set(train_phish_raw["text"].tolist())
    aug_pool = train_phish_aug[~train_phish_aug["text"].isin(raw_texts)].drop_duplicates(subset=["text"]).copy()

    if len(train_phish_raw) >= target_phish:
        phish = train_phish_raw.sample(n=target_phish, random_state=SEED, replace=False)
    else:
        need_aug = min(target_phish - len(train_phish_raw), len(aug_pool))
        sampled_aug = aug_pool.sample(n=need_aug, random_state=SEED, replace=False) if need_aug > 0 else aug_pool.iloc[0:0].copy()
        phish = pd.concat([train_phish_raw, sampled_aug], ignore_index=True)

    out = pd.concat([train_normal, phish], ignore_index=True)
    return out.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def stats(df: pd.DataFrame) -> dict:
    vc = df["label"].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "label_0": int(vc.get(0, 0)),
        "label_1": int(vc.get(1, 0)),
        "normal_to_phish": float(vc.get(0, 0) / max(1, vc.get(1, 0))),
    }


def process_task(task: str, normal_file: str, phish_raw_file: str, phish_aug_file: str, normal_to_phish_ratio: int):
    normal_raw = attach_source_ids(load_clean(BASE_DIR / normal_file, 0), f"{task}_normal")
    phish_raw = attach_source_ids(load_clean(BASE_DIR / phish_raw_file, 1), f"{task}_phish")
    phish_aug = map_aug_to_raw_sources(phish_raw, load_clean(BASE_DIR / phish_aug_file, 1))

    n_train, n_valid, n_test = group_split_70_15_15(normal_raw)
    p_train_raw, p_valid_raw, p_test_raw = group_split_70_15_15(phish_raw)
    train_sources = set(p_train_raw["source_id"].tolist())
    p_train_aug = phish_aug[phish_aug["source_id"].isin(train_sources)].copy()

    train_imb = make_imbalanced_train(n_train, p_train_raw, p_train_aug, normal_to_phish_ratio)
    valid_real = pd.concat([n_valid, p_valid_raw], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    test_real = pd.concat([n_test, p_test_raw], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    out_train = BASE_DIR / f"train_{task}_v3_grouped_imbalance_r{normal_to_phish_ratio}.csv"
    train_imb.to_csv(out_train, index=False, encoding="utf-8-sig")
    return {
        "task": task,
        "train_file": out_train.name,
        "train_stats": stats(train_imb),
        "valid_stats": stats(valid_real),
        "test_stats": stats(test_real),
    }


def main():
    parser = argparse.ArgumentParser(description="Build grouped v3 imbalanced datasets")
    parser.add_argument("--normal-to-phish-ratio", type=int, default=5)
    args = parser.parse_args()

    sms = process_task("sms", "chat.csv", "alert.csv", "alert_augmented_2680.csv", args.normal_to_phish_ratio)
    phone = process_task("phone", "final_balanced_normal_data.csv", "processed_phishing_data.csv", "phone_augmented_6950.csv", args.normal_to_phish_ratio)
    report = {
        "seed": SEED,
        "normal_to_phish_ratio": args.normal_to_phish_ratio,
        "results": [sms, phone],
    }
    out = BASE_DIR / f"preprocessing_report_v3_grouped_imbalance_r{args.normal_to_phish_ratio}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
