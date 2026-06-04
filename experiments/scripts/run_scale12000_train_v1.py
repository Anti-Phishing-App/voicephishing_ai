"""Train RF + KoELECTRA on scale12000 datasets (same hyperparams as ext_v1)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

EXPERIMENTS = [
    ("train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_noaug.csv", "r5_ext_v1_scale12000_noaug"),
    ("train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_aug.csv", "r5_ext_v1_scale12000_aug"),
]


def main():
    for train_file, run_tag in EXPERIMENTS:
        subprocess.run(
            [
                PY,
                str(ROOT / "train_grouped_koelectra_v3_imbalance.py"),
                "--task",
                "call",
                "--epochs",
                "3",
                "--train-batch-size",
                "8",
                "--eval-batch-size",
                "16",
                "--normal-to-phish-ratio",
                "5",
                "--target-fpr",
                "0.01",
                "--train-file",
                train_file,
                "--run-tag",
                run_tag,
            ],
            check=True,
            cwd=str(ROOT.parent),
        )
    subprocess.run([PY, str(ROOT / "train_grouped_rf_v3_scale12000.py")], check=True, cwd=str(ROOT.parent))
    print("scale12000 training complete")


if __name__ == "__main__":
    main()
