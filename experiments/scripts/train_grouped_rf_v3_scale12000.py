import json
from pathlib import Path

from train_grouped_rf_v3_ext_experiments import RF_DIR, TARGET_FPR, train_one

EXPERIMENTS = [
    {
        "name": "r5_ext_v1_scale12000_noaug",
        "ratio": 5,
        "run_tag": "r5_ext_v1_scale12000_noaug",
        "train_file": "train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_noaug.csv",
    },
    {
        "name": "r5_ext_v1_scale12000_aug",
        "ratio": 5,
        "run_tag": "r5_ext_v1_scale12000_aug",
        "train_file": "train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_aug.csv",
    },
]


def main():
    RF_DIR.mkdir(parents=True, exist_ok=True)
    results = [train_one(exp) for exp in EXPERIMENTS]
    out = Path(__file__).resolve().parent / "training_summary_v3_grouped_rf_scale12000_v1.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
