# voicephishing_ai (CALL 백업)

보이스피싱(CALL) **데이터 전처리 · 실험 · 평가** 기록용 레포입니다.  
모델 가중치는 Git에 포함하지 않습니다 (`final/MODEL_EXPORT.md` 참고).

## 폴더 구조

| 경로 | 내용 |
|------|------|
| `preprocess/scripts/` | v3 grouped, imbalance, ext_v1, scale12000, holdout 빌드 스크립트 |
| `preprocess/reports/` | 전처리·병합 JSON 리포트 |
| `datasets/eval/` | valid / test_realistic / future_holdout |
| `datasets/train/{experiment_id}/` | 실험별 train CSV (폴더명 = 조건) |
| `experiments/scripts/` | KoELECTRA·RF 학습 및 평가 스크립트 |
| `experiments/results/` | **metrics.json만** (koelectra / rf) |
| `eval/` | hard-negative, RF vs KE, holdout 비교 |
| `final/` | 최종 모델 manifest |

## 실험 조건 읽는 법

`datasets/train/` 및 `experiments/results/` 폴더명:

- `r5_baseline` — grouped split, 정상:피싱 5:1, 외부 정상 없음
- `r10_baseline` — 10:1
- `r5_ext_v1_aug` / `noaug` — 콜센터 정상 +2000, LLM 증강 on/off
- `r5_ext_v1_scale12000_aug` — train 12,000, **최종 후보**

상세 표: [EXPERIMENTS_CALL.md](EXPERIMENTS_CALL.md)

## 원본 데이터 (Git 제외)

용량 큰 파일은 로컬만 보관:

- `guppy_model_test/csv/external_phone_normal_pool_v1.csv` (~300MB)
- 학습된 KoELECTRA weights (`.safetensors` / zip)

## 스크립트 실행 참고

스크립트는 `guppy_model_test` 기준 경로(`csv/`, `model/`)로 작성된 경우가 있습니다.  
이 레포에서 재실행 시 `datasets/`, `experiments/results/` 경로에 맞게 수정하거나, 원본 `guppy_model_test`에서 실행하세요.

## 최종 모델

- Manifest: `final/FINAL_MODEL_CALL_v1.json`
- Weights: `final/MODEL_EXPORT.md`
