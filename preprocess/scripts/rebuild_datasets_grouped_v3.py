import json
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
    if len(raw_df) == 0 or len(aug_df) == 0:
        raise ValueError("원본/증강 피싱 데이터가 비어 있습니다.")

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

    # holdout(30%)를 valid/test 각각 15%로 분리
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=SEED)
    valid_rel_idx, test_rel_idx = next(splitter2.split(hold_df, groups=hold_df["source_id"]))
    valid_df = hold_df.iloc[valid_rel_idx].copy()
    test_df = hold_df.iloc[test_rel_idx].copy()

    return train_df.reset_index(drop=True), valid_df.reset_index(drop=True), test_df.reset_index(drop=True)


def balance_train_with_aug(train_normal: pd.DataFrame, train_phish_raw: pd.DataFrame, train_phish_aug: pd.DataFrame):
    target_normal = len(train_normal)
    raw_texts = set(train_phish_raw["text"].tolist())
    aug_pool = train_phish_aug[~train_phish_aug["text"].isin(raw_texts)].copy()
    aug_pool = aug_pool.drop_duplicates(subset=["text"]).copy()
    max_unique_phish = len(train_phish_raw) + len(aug_pool)
    target_each = min(target_normal, max_unique_phish)
    need_aug = max(0, target_each - len(train_phish_raw))

    sampled_aug = aug_pool.sample(n=need_aug, replace=False, random_state=SEED) if need_aug > 0 else aug_pool.iloc[0:0].copy()
    phish_train = pd.concat([train_phish_raw, sampled_aug], ignore_index=True)
    if len(phish_train) > target_each:
        phish_train = phish_train.sample(n=target_each, random_state=SEED, replace=False)

    normal_train = train_normal.sample(n=target_each, random_state=SEED, replace=False) if target_each < target_normal else train_normal
    train_df = pd.concat([normal_train, phish_train], ignore_index=True)
    return train_df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def make_balanced_test(test_realistic: pd.DataFrame):
    n0 = test_realistic[test_realistic["label"] == 0]
    n1 = test_realistic[test_realistic["label"] == 1]
    n = min(len(n0), len(n1))
    out = pd.concat(
        [
            n0.sample(n=n, random_state=SEED, replace=False),
            n1.sample(n=n, random_state=SEED, replace=False),
        ],
        ignore_index=True,
    )
    return out.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def stats(df: pd.DataFrame) -> dict:
    vc = df["label"].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "label_0": int(vc.get(0, 0)),
        "label_1": int(vc.get(1, 0)),
        "unique_source_ids": int(df["source_id"].nunique()) if "source_id" in df.columns else None,
        "duplicates_by_text": int(df.duplicated(subset=["text"]).sum()),
    }


def overlap_by_text(a: pd.DataFrame, b: pd.DataFrame) -> int:
    return int(len(set(a["text"].tolist()) & set(b["text"].tolist())))


def overlap_by_source(a: pd.DataFrame, b: pd.DataFrame) -> int:
    return int(len(set(a["source_id"].tolist()) & set(b["source_id"].tolist())))


def process_task(task: str, normal_file: str, phish_raw_file: str, phish_aug_file: str):
    normal_raw = attach_source_ids(load_clean(BASE_DIR / normal_file, 0), f"{task}_normal")
    phish_raw = attach_source_ids(load_clean(BASE_DIR / phish_raw_file, 1), f"{task}_phish")
    phish_aug = load_clean(BASE_DIR / phish_aug_file, 1)
    phish_aug = map_aug_to_raw_sources(phish_raw, phish_aug)

    n_train, n_valid, n_test = group_split_70_15_15(normal_raw)
    p_train_raw, p_valid_raw, p_test_raw = group_split_70_15_15(phish_raw)

    # train 피싱 그룹에 속한 증강만 학습으로 허용
    train_phish_sources = set(p_train_raw["source_id"].tolist())
    p_train_aug = phish_aug[phish_aug["source_id"].isin(train_phish_sources)].copy()

    train_bal = balance_train_with_aug(n_train, p_train_raw, p_train_aug)
    valid_real = pd.concat([n_valid, p_valid_raw], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    test_real = pd.concat([n_test, p_test_raw], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    test_bal = make_balanced_test(test_real)

    out_train = BASE_DIR / f"train_{task}_v3_grouped.csv"
    out_valid = BASE_DIR / f"valid_{task}_realistic_v3_grouped.csv"
    out_test_real = BASE_DIR / f"test_{task}_realistic_v3_grouped.csv"
    out_test_bal = BASE_DIR / f"test_{task}_balanced_v3_grouped.csv"

    train_bal.to_csv(out_train, index=False, encoding="utf-8-sig")
    valid_real.to_csv(out_valid, index=False, encoding="utf-8-sig")
    test_real.to_csv(out_test_real, index=False, encoding="utf-8-sig")
    test_bal.to_csv(out_test_bal, index=False, encoding="utf-8-sig")

    return {
        "task": task,
        "outputs": {
            "train_balanced": out_train.name,
            "valid_realistic": out_valid.name,
            "test_realistic": out_test_real.name,
            "test_balanced": out_test_bal.name,
        },
        "stats": {
            "train_balanced": stats(train_bal),
            "valid_realistic": stats(valid_real),
            "test_realistic": stats(test_real),
            "test_balanced": stats(test_bal),
        },
        "overlap_checks": {
            "text_train_valid": overlap_by_text(train_bal, valid_real),
            "text_train_test": overlap_by_text(train_bal, test_real),
            "text_valid_test": overlap_by_text(valid_real, test_real),
            "source_train_valid": overlap_by_source(train_bal, valid_real),
            "source_train_test": overlap_by_source(train_bal, test_real),
            "source_valid_test": overlap_by_source(valid_real, test_real),
        },
        "augmentation_mapping_quality": {
            "aug_rows": int(len(phish_aug)),
            "avg_cosine_distance": float(phish_aug["mapped_cosine_distance"].mean()),
            "max_cosine_distance": float(phish_aug["mapped_cosine_distance"].max()),
        },
    }


def main():
    sms = process_task("sms", "chat.csv", "alert.csv", "alert_augmented_2680.csv")
    phone = process_task("phone", "final_balanced_normal_data.csv", "processed_phishing_data.csv", "phone_augmented_6950.csv")

    report = {"seed": SEED, "results": [sms, phone]}
    report_path = BASE_DIR / "preprocessing_report_v3_grouped.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("group 기반 전처리 완료")
    print(f"report: {report_path.name}")
    for res in report["results"]:
        print("-" * 60)
        print(res["task"], res["outputs"])
        print("stats", res["stats"])
        print("overlap_checks", res["overlap_checks"])
        print("augmentation_mapping_quality", res["augmentation_mapping_quality"])


if __name__ == "__main__":
    main()
