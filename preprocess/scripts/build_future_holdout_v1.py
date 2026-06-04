import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


SEED = 42
SIM_THRESHOLD = 0.9
SAMPLE_N = 500
VERSION = "v1"

ROOT = Path(__file__).resolve().parent.parent.parent
CSV_DIR = ROOT / "csv"
HOLDOUT_DIR = Path(__file__).resolve().parent

CANDIDATES = CSV_DIR / "external_phone_normal_candidates_noevaloverlap_v1.csv"
OUT_CSV = HOLDOUT_DIR / f"future_holdout_call_normal_{VERSION}.csv"
OUT_MANIFEST = HOLDOUT_DIR / f"future_holdout_manifest_{VERSION}.json"

EXT_TRAIN_GLOBS = [
    "train_phone_v3_grouped_imbalance_r5_ext_v1.csv",
    "train_phone_v3_grouped_imbalance_r5_ext_v1_noaug.csv",
    "train_phone_v3_grouped_imbalance_r5_ext_v1_aug.csv",
    "train_phone_v3_grouped_imbalance_r10_ext_v1_noaug.csv",
    "train_phone_v3_grouped_imbalance_r10_ext_v1_aug.csv",
]

EVAL_FILES = [
    CSV_DIR / "valid_phone_realistic_v3_grouped.csv",
    CSV_DIR / "test_phone_realistic_v3_grouped.csv",
    CSV_DIR / "test_phone_balanced_v3_grouped.csv",
    CSV_DIR / "test_phone_realistic_v2.csv",
    CSV_DIR / "test_phone.csv",
]

HARD_NEGATIVE = ROOT / "model" / "test" / "hard_negative_eval.csv"


def norm_text(s: str) -> str:
    return " ".join(str(s).strip().split())


def read_texts(path: Path, task_filter: str | None = None) -> list[str]:
    df = pd.read_csv(path)
    if task_filter and "task" in df.columns:
        df = df[df["task"].astype(str).str.lower() == task_filter.lower()]
    texts = df["text"].fillna("").astype(str).map(norm_text)
    return texts[texts.str.len() > 0].tolist()


def mark_near_overlap(cand_df: pd.DataFrame, ref_texts: list[str], threshold: float) -> pd.DataFrame:
    if len(cand_df) == 0 or len(ref_texts) == 0:
        out = cand_df.copy()
        out["nearest_forbidden_similarity"] = 0.0
        out["near_overlap_forbidden"] = False
        return out
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    ref_x = vectorizer.fit_transform(ref_texts)
    cand_x = vectorizer.transform(cand_df["text"].tolist())
    nn = NearestNeighbors(n_neighbors=1, metric="cosine", algorithm="brute").fit(ref_x)
    dists, _ = nn.kneighbors(cand_x, return_distance=True)
    sim = 1.0 - dists[:, 0]
    out = cand_df.copy()
    out["nearest_forbidden_similarity"] = sim
    out["near_overlap_forbidden"] = out["nearest_forbidden_similarity"] >= threshold
    return out


def load_forbidden_texts() -> tuple[list[str], dict]:
    forbidden = []
    stats = {"files": {}}

    for name in EXT_TRAIN_GLOBS:
        p = CSV_DIR / name
        if not p.exists():
            continue
        texts = read_texts(p)
        forbidden.extend(texts)
        stats["files"][name] = len(texts)

    for p in EVAL_FILES:
        if p.exists():
            texts = read_texts(p)
            forbidden.extend(texts)
            stats["files"][p.name] = len(texts)

    if HARD_NEGATIVE.exists():
        hn = read_texts(HARD_NEGATIVE, task_filter="call")
        forbidden.extend(hn)
        stats["files"]["hard_negative_eval_call"] = len(hn)

    forbidden = list({norm_text(t) for t in forbidden if norm_text(t)})
    stats["forbidden_unique"] = len(forbidden)
    return forbidden, stats


def main():
    if not CANDIDATES.exists():
        raise FileNotFoundError(f"Missing candidates file: {CANDIDATES}")

    cand = pd.read_csv(CANDIDATES)
    cand["text"] = cand["text"].fillna("").astype(str).map(norm_text)
    cand = cand[cand["text"].str.len() > 0].drop_duplicates(subset=["text"]).reset_index(drop=True)
    rows_initial = len(cand)

    forbidden, forbidden_stats = load_forbidden_texts()
    forbidden_set = set(forbidden)

    cand["exact_overlap_forbidden"] = cand["text"].isin(forbidden_set)
    exact_removed = int(cand["exact_overlap_forbidden"].sum())
    after_exact = cand[~cand["exact_overlap_forbidden"]].copy().reset_index(drop=True)

    marked = mark_near_overlap(after_exact, forbidden, SIM_THRESHOLD)
    near_removed = int(marked["near_overlap_forbidden"].sum())
    eligible = marked[~marked["near_overlap_forbidden"]].copy().reset_index(drop=True)

    sample_n = min(SAMPLE_N, len(eligible))
    if sample_n == 0:
        raise RuntimeError("No eligible rows left for future_holdout sampling.")

    sampled = eligible.sample(n=sample_n, random_state=SEED, replace=False).copy().reset_index(drop=True)
    out = pd.DataFrame(
        {
            "text": sampled["text"],
            "label": 0,
            "task": "call",
            "split": "future_holdout",
            "source_id": [f"future_holdout_call_{VERSION}_{i:06d}" for i in range(len(sampled))],
            "source_dataset": "external_callcenter_candidates_noevaloverlap",
            "locked_version": VERSION,
        }
    )
    if "domain" in sampled.columns:
        out["domain"] = sampled["domain"].values
    if "category" in sampled.columns:
        out["category"] = sampled["category"].values
    if "source_field" in sampled.columns:
        out["source_field"] = sampled["source_field"].values

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    manifest = {
        "version": VERSION,
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "sim_threshold": SIM_THRESHOLD,
        "target_sample_n": SAMPLE_N,
        "actual_sample_n": int(len(out)),
        "candidates_file": str(CANDIDATES),
        "output_csv": str(OUT_CSV),
        "counts": {
            "candidates_initial": rows_initial,
            "exact_overlap_removed": exact_removed,
            "near_overlap_removed": near_removed,
            "eligible_after_filters": int(len(eligible)),
        },
        "forbidden_sources": forbidden_stats,
        "policy_file": str(HOLDOUT_DIR / "future_holdout_policy_v1.md"),
        "notes": [
            "normal-only holdout; FPR is the primary metric",
            "do not use for training or threshold tuning",
        ],
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUT_CSV}")
    print(f"saved: {OUT_MANIFEST}")
    print(f"rows: {len(out)} (eligible={len(eligible)})")


if __name__ == "__main__":
    main()
