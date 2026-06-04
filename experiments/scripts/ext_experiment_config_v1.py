from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "csv"
MODEL_DIR = ROOT / "model"

TARGET_FPR = 0.01
SEED = 42

VALID_CALL = "valid_phone_realistic_v3_grouped.csv"
TEST_REAL_CALL = "test_phone_realistic_v3_grouped.csv"
HARD_NEGATIVE = MODEL_DIR / "test" / "hard_negative_eval.csv"
FUTURE_HOLDOUT = CSV_DIR / "future_holdout" / "future_holdout_call_normal_v1.csv"

EXPERIMENTS = [
    {
        "name": "r5_ext_v1_noaug",
        "ratio": 5,
        "run_tag": "r5_ext_v1_noaug",
        "train_file": "train_phone_v3_grouped_imbalance_r5_ext_v1_noaug.csv",
    },
    {
        "name": "r5_ext_v1_aug",
        "ratio": 5,
        "run_tag": "r5_ext_v1_aug",
        "train_file": "train_phone_v3_grouped_imbalance_r5_ext_v1_aug.csv",
    },
    {
        "name": "r10_ext_v1_noaug",
        "ratio": 10,
        "run_tag": "r10_ext_v1_noaug",
        "train_file": "train_phone_v3_grouped_imbalance_r10_ext_v1_noaug.csv",
    },
    {
        "name": "r10_ext_v1_aug",
        "ratio": 10,
        "run_tag": "r10_ext_v1_aug",
        "train_file": "train_phone_v3_grouped_imbalance_r10_ext_v1_aug.csv",
    },
]


def run_suffix(ratio: int, run_tag: str) -> str:
    return f"_r{ratio}_{run_tag}"
