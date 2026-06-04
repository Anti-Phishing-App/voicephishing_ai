import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "csv"
EXTERNAL_ROOT = Path(r"C:\Users\sally\Downloads\022.민원(콜센터) 질의-응답 데이터\01.데이터\1.Training")

OUT_POOL = CSV_DIR / "external_phone_normal_pool_v1.csv"
OUT_FILTERED = CSV_DIR / "external_phone_normal_candidates_noevaloverlap_v1.csv"
OUT_MERGED = CSV_DIR / "train_phone_v3_grouped_imbalance_r5_ext_v1.csv"
OUT_REPORT = CSV_DIR / "external_phone_merge_report_v1.json"

SIM_THRESHOLD = 0.9
MAX_APPEND_NORMAL = 2000
SEED = 42

TEXT_FIELDS = [
    "고객질문(요청)",
    "상담사질문(요청)",
    "고객답변",
    "상담사답변",
]


def norm_text(s: str) -> str:
    t = str(s).strip()
    return " ".join(t.split())


def load_external_rows():
    rows = []
    json_files = sorted(EXTERNAL_ROOT.rglob("*.json"))
    for f in json_files:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict):
                continue
            domain = str(item.get("도메인", ""))
            category = str(item.get("카테고리", ""))
            dialog_id = str(item.get("대화셋일련번호", ""))
            speaker = str(item.get("화자", ""))
            for field in TEXT_FIELDS:
                text = norm_text(item.get(field, ""))
                if len(text) < 10:
                    continue
                rows.append(
                    {
                        "text": text,
                        "label": 0,
                        "task": "call",
                        "domain": domain,
                        "category": category,
                        "dialog_id": dialog_id,
                        "speaker": speaker,
                        "source_file": str(f),
                        "source_field": field,
                    }
                )
    return pd.DataFrame(rows)


def exact_overlap_count(a: pd.Series, b: pd.Series) -> int:
    return int(len(set(a.tolist()) & set(b.tolist())))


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


def main():
    # 1) 외부 데이터 적재/정제
    ext = load_external_rows()
    ext["text"] = ext["text"].map(norm_text)
    ext = ext.drop_duplicates(subset=["text"]).reset_index(drop=True)
    OUT_POOL.write_text("", encoding="utf-8") if len(ext) == 0 else ext.to_csv(OUT_POOL, index=False, encoding="utf-8-sig")

    # 2) eval 셋 중복/유사 제거 기준 준비
    eval_files = [
        CSV_DIR / "valid_phone_realistic_v3_grouped.csv",
        CSV_DIR / "test_phone_realistic_v3_grouped.csv",
        CSV_DIR / "test_phone_balanced_v3_grouped.csv",
        CSV_DIR / "test_phone_realistic_v2.csv",
        CSV_DIR / "test_phone.csv",
    ]
    eval_df = pd.concat([pd.read_csv(p)[["text"]] for p in eval_files], ignore_index=True)
    eval_df["text"] = eval_df["text"].fillna("").astype(str).map(norm_text)
    eval_df = eval_df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    # exact overlap 제거
    ext["exact_overlap_eval"] = ext["text"].isin(set(eval_df["text"].tolist()))
    exact_removed = int(ext["exact_overlap_eval"].sum())
    cand = ext[~ext["exact_overlap_eval"]].copy().reset_index(drop=True)

    # near overlap 제거
    cand_marked = mark_near_overlap(cand, eval_df["text"].tolist(), SIM_THRESHOLD)
    near_removed = int(cand_marked["near_overlap"].sum())
    filtered = cand_marked[~cand_marked["near_overlap"]].copy().reset_index(drop=True)
    filtered.to_csv(OUT_FILTERED, index=False, encoding="utf-8-sig")

    # 3) r5 train에 병합 초안 생성
    train_r5 = pd.read_csv(CSV_DIR / "train_phone_v3_grouped_imbalance_r5.csv")
    train_r5["text"] = train_r5["text"].fillna("").astype(str).map(norm_text)

    # 기존 train exact overlap 제거 후 샘플링
    filtered2 = filtered[~filtered["text"].isin(set(train_r5["text"].tolist()))].copy().reset_index(drop=True)
    append_n = min(MAX_APPEND_NORMAL, len(filtered2))
    add_rows = filtered2.sample(n=append_n, random_state=SEED, replace=False).copy() if append_n > 0 else filtered2.iloc[0:0].copy()

    add_rows = add_rows[["text", "label"]].copy()
    add_rows["source_id"] = [f"external_callcenter_{i:06d}" for i in range(len(add_rows))]
    add_rows["is_augmented"] = False
    add_rows["mapped_cosine_distance"] = None

    merged = pd.concat([train_r5, add_rows], ignore_index=True).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    merged.to_csv(OUT_MERGED, index=False, encoding="utf-8-sig")

    # 리포트
    report = {
        "external_root": str(EXTERNAL_ROOT),
        "external_json_files": int(len(list(EXTERNAL_ROOT.rglob("*.json")))),
        "raw_rows_before_dedup": int(load_external_rows().shape[0]),
        "rows_after_text_dedup": int(len(ext)),
        "eval_rows_unique": int(len(eval_df)),
        "exact_overlap_removed": exact_removed,
        "near_overlap_removed_similarity_ge_0_9": near_removed,
        "rows_after_eval_filter": int(len(filtered)),
        "rows_after_train_exact_filter": int(len(filtered2)),
        "appended_to_r5_train": int(len(add_rows)),
        "merged_train_rows": int(len(merged)),
        "output_files": {
            "external_pool": str(OUT_POOL),
            "filtered_candidates": str(OUT_FILTERED),
            "merged_train_draft": str(OUT_MERGED),
        },
    }
    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_POOL}")
    print(f"saved: {OUT_FILTERED}")
    print(f"saved: {OUT_MERGED}")
    print(f"saved: {OUT_REPORT}")


if __name__ == "__main__":
    main()
