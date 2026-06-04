# Future Holdout Policy v1 (CALL, normal-only)

## Purpose

`future_holdout` is a **locked evaluation set** for final generalization checks.
It must never be used for training, augmentation, threshold tuning, or hard-negative construction.

## Scope (v1)

- Task: `call` only
- Label: `0` (normal) only — no new phishing data in v1
- Primary metric: **FPR** (fraction of normals predicted as phishing)
- Do **not** report TPR/accuracy as primary metrics on this set

## Forbidden uses

- Training (any `train_*` CSV)
- Validation threshold search (use `valid_phone_realistic_v3_grouped.csv` only)
- Hard-negative pool construction
- External normal append sampling for `ext_v1` experiments

## Build rules (v1)

1. Start from `csv/external_phone_normal_candidates_noevaloverlap_v1.csv`
2. Remove exact text overlap with:
   - all `train_phone_*_ext_v1_*` files
   - `valid_*`, `test_*` (v2/v3 grouped)
   - `model/test/hard_negative_eval.csv` (call rows)
3. Remove near-duplicates (char TF-IDF cosine similarity >= 0.9) vs the same forbidden union
4. Sample **500** rows with `seed=42` and lock to `future_holdout_call_normal_v1.csv`

## Evaluation rules

- Use threshold fixed from each model's **validation** tuning (`target_fpr=0.01`)
- Do not retune threshold on `future_holdout`
- Compare models on the same locked 500 rows only

## Versioning

- Bump filename suffix (`_v2`) when changing sample or exclusion rules
- Never edit locked CSV in place; create a new version file
