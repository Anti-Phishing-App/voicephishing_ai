# CALL 최종 모델 (Git 미포함)

| 항목 | 값 |
|------|-----|
| experiment_id | `r5_ext_v1_scale12000_aug` |
| threshold | `0.01` (valid FPR 기준) |
| train | `datasets/train/r5_ext_v1_scale12000_aug/train_phone_v3_grouped_imbalance_r5_ext_v1_scale12000_aug.csv` |
| metrics | `experiments/results/koelectra/r5_ext_v1_scale12000_aug/metrics.json` |

## 가중치 위치 (로컬·수동 배포)

원본 학습 레포:

```
guppy_model_test/model/call(KE)/call_koelectra_model_v3_imbalance_r5_r5_ext_v1_scale12000_aug/
```

배포 서버 (이름 단축본):

```
pyserver_v2/model/call(KE)/call_koelectra_model_v3/
```

압축본이 있으면 zip 경로를 여기에 적어 두세요:

```
(로컬 경로)/call_koelectra_model_v3_imbalance_r5_r5_ext_v1_scale12000_aug.zip
```

## 서버 환경 변수 예시

```
PHONE_ML_BACKEND=koelectra
PHONE_KE_MODEL_DIR=./model/call(KE)/call_koelectra_model_v3
PHONE_ML_THRESHOLD=0.01
```
