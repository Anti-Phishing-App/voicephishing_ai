# CALL 실험 목록

폴더명 = `experiment_id`. metrics는 `experiments/results/{koelectra|rf}/{experiment_id}/metrics.json`.

| experiment_id | train CSV | 조건 요약 |
|---------------|-----------|-----------|
| `r5_baseline` | `train_phone_v3_grouped_imbalance_r5.csv` | v3 grouped, 5:1, ext 없음 |
| `r10_baseline` | `train_phone_v3_grouped_imbalance_r10.csv` | v3 grouped, 10:1 |
| `r5_ext_v1_aug` | `..._r5_ext_v1_aug.csv` | +외부 콜센터 정상, LLM 증강 ON |
| `r5_ext_v1_noaug` | `..._r5_ext_v1_noaug.csv` | +외부 정상, 증강 OFF |
| `r10_ext_v1_aug` | `..._r10_ext_v1_aug.csv` | 10:1 + ext + aug |
| `r10_ext_v1_noaug` | `..._r10_ext_v1_noaug.csv` | 10:1 + ext, aug OFF |
| `r5_ext_v1_scale12000_aug` | `..._scale12000_aug.csv` | **12k**, ~7:1, ext, aug — **최종** |
| `r5_ext_v1_scale12000_noaug` | `..._scale12000_noaug.csv` | 12k, ext, aug OFF (대조) |

## 전처리 순서

1. `rebuild_datasets_grouped_v3.py` → grouped split + realistic eval
2. `rebuild_datasets_grouped_v3_imbalance.py` → r5 / r10 train
3. `prepare_external_callcenter_merge_v1.py` → ext pool
4. `build_call_ext_experiment_sets_v1.py` → ext_v1 aug/noaug train
5. `build_call_ext_scale12000_v1.py` → 12k train
6. `build_future_holdout_v1.py` → holdout 500 (eval 전용)

## 평가 (공통)

- Valid threshold: FPR ≤ 1% on `valid_phone_realistic_v3_grouped.csv`
- Test: `test_phone_realistic_v3_grouped.csv`
- Hard-negative: `eval/hard_negative/`
- Future holdout: `datasets/eval/future_holdout_call_normal_v1.csv`

## 비교 리포트

- RF vs KoELECTRA: `eval/comparisons/rf_ke_fair_comparison_report_v1.json`
- scale12000 vs baseline: `eval/comparisons/scale12000_vs_baseline_comparison_v1.json`
