import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


SEED = 42
SIM_THRESHOLD = 0.9
MAX_APPEND_NORMAL = 2000

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "csv"
EXTERNAL_ROOT = Path(r"C:\Users\sally\Downloads\022.민원(콜센터) 질의-응답 데이터\01.데이터\1.Training")

TEXT_FIELDS = [
    "고객질문(요청)",
    "상담사질문(요청)",
    "고객답변",
    "상담사답변",
]


def norm_text(s: str) -> str:
    return " ".join(str(s).strip().split())


def read_text_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["text"] = df["text"].fillna("").astype(str).map(norm_text)
    return df


def load_external_pool() -> pd.DataFrame:
    rows = []
    for fp in sorted(EXTERNAL_ROOT.rglob("*.json")):
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            for field in TEXT_FIELDS:
                txt = norm_text(item.get(field, ""))
                if len(txt) < 10:
                    continue
                rows.append({"text": txt, "label": 0, "source_file": str(fp), "source_field": field})
    ext = pd.DataFrame(rows)
    if len(ext) == 0:
        return ext
    ext = ext.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return ext


def mark_near_overlap(cand_df: pd.DataFrame, ref_texts: list[str], threshold: float) -> pd.DataFrame:
    if len(cand_df) == 0 or len(ref_texts) == 0:
        out = cand_df.copy()
        out["nearest_ref_similarity"] = 0.0
        out["near_overlap"] = False
        return out
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    ref_x = vectorizer.fit_transform(ref_texts)
    cand_x = vectorizer.transform(cand_df["text"].tolist())
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(ref_x)
    dists, _ = nn.kneighbors(cand_x, return_distance=True)
    sim = 1.0 - dists[:, 0]
    out = cand_df.copy()
    out["nearest_ref_similarity"] = sim
    out["near_overlap"] = out["nearest_ref_similarity"] >= threshold
    return out


def load_eval_unique_texts() -> list[str]:
    eval_files = [
        CSV_DIR / "valid_phone_realistic_v3_grouped.csv",
        CSV_DIR / "test_phone_realistic_v3_grouped.csv",
        CSV_DIR / "test_phone_balanced_v3_grouped.csv",
        CSV_DIR / "test_phone_realistic_v2.csv",
        CSV_DIR / "test_phone.csv",
    ]
    ev = pd.concat([read_text_df(p)[["text"]] for p in eval_files], ignore_index=True)
    ev = ev.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return ev["text"].tolist()


def build_aug_on_base(ratio: int) -> pd.DataFrame:
    base = read_text_df(CSV_DIR / "train_phone_v3_grouped.csv")
    normal = base[base["label"] == 0].copy()
    phish = base[base["label"] == 1].copy()
    target_phish = max(1, len(normal) // ratio)
    phish_pick = phish.sample(n=min(target_phish, len(phish)), random_state=SEED, replace=False).copy()
    out = pd.concat([normal, phish_pick], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return out


def attach_external(base_df: pd.DataFrame, append_df: pd.DataFrame) -> pd.DataFrame:
    add = append_df[["text", "label"]].copy()
    add["source_id"] = [f"external_callcenter_{i:06d}" for i in range(len(add))]
    add["is_augmented"] = False
    add["mapped_cosine_distance"] = None
    merged = pd.concat([base_df, add], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return merged


def ratio_report(df: pd.DataFrame) -> dict:
    vc = df["label"].value_counts().to_dict()
    l0 = int(vc.get(0, 0))
    l1 = int(vc.get(1, 0))
    aug_true = int(df["is_augmented"].astype(str).str.lower().eq("true").sum()) if "is_augmented" in df.columns else 0
    return {
        "rows": int(len(df)),
        "label_0": l0,
        "label_1": l1,
        "normal_to_phish": float(l0 / max(1, l1)),
        "aug_true": aug_true,
        "aug_ratio": float(aug_true / max(1, len(df))),
    }


def main():
    ext = load_external_pool()
    eval_texts = load_eval_unique_texts()
    ext["exact_overlap_eval"] = ext["text"].isin(set(eval_texts))
    ext_non_exact = ext[~ext["exact_overlap_eval"]].copy().reset_index(drop=True)
    ext_marked = mark_near_overlap(ext_non_exact, eval_texts, SIM_THRESHOLD)
    ext_filtered = ext_marked[~ext_marked["near_overlap"]].copy().reset_index(drop=True)

    outputs = {}
    for ratio in (5, 10):
        base_no_aug = read_text_df(CSV_DIR / f"train_phone_v3_grouped_imbalance_r{ratio}.csv")
        base_aug = build_aug_on_base(ratio)

        # aug on/off 비교 공정성을 위해 동일 external 샘플을 붙인다.
        union_train_texts = set(base_no_aug["text"].tolist()) | set(base_aug["text"].tolist())
        eligible = ext_filtered[~ext_filtered["text"].isin(union_train_texts)].copy().reset_index(drop=True)
        append_n = min(MAX_APPEND_NORMAL, len(eligible))
        append_rows = eligible.sample(n=append_n, random_state=SEED + ratio, replace=False).copy() if append_n > 0 else eligible.iloc[0:0].copy()

        ds_no_aug = attach_external(base_no_aug, append_rows)
        ds_aug = attach_external(base_aug, append_rows)

        out_no_aug = CSV_DIR / f"train_phone_v3_grouped_imbalance_r{ratio}_ext_v1_noaug.csv"
        out_aug = CSV_DIR / f"train_phone_v3_grouped_imbalance_r{ratio}_ext_v1_aug.csv"
        ds_no_aug.to_csv(out_no_aug, index=False, encoding="utf-8-sig")
        ds_aug.to_csv(out_aug, index=False, encoding="utf-8-sig")

        outputs[f"r{ratio}_ext_v1_noaug"] = {"file": str(out_no_aug), **ratio_report(ds_no_aug)}
        outputs[f"r{ratio}_ext_v1_aug"] = {"file": str(out_aug), **ratio_report(ds_aug)}
        outputs[f"r{ratio}_append_shared"] = {"append_rows": int(len(append_rows))}

    report = {
        "seed": SEED,
        "sim_threshold": SIM_THRESHOLD,
        "max_append_normal": MAX_APPEND_NORMAL,
        "external_raw_rows": int(len(ext)),
        "external_after_eval_exact_near_filter": int(len(ext_filtered)),
        "outputs": outputs,
    }
    out_report = CSV_DIR / "external_call_experiment_build_report_v1.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out_report}")


if __name__ == "__main__":
    main()
