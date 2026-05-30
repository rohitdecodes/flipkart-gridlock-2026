# CHECKPOINT 1 REPORT — Flipkart Gridlock 2.0

## 1. Files Created

| File / Folder | Purpose |
|---|---|
| `data/raw/` | Stores original datasets (train.csv, test.csv, sample_submission.csv) |
| `data/processed/` | Reserved for engineered feature matrices |
| `notebooks/` | Reserved for future EDA and modeling notebooks |
| `src/` | Source code directory |
| `models/` | Reserved for serialized model artifacts |
| `predictions/oof/` | Reserved for out-of-fold prediction arrays |
| `predictions/test/` | Reserved for test-set prediction arrays |
| `submissions/` | Reserved for competition submission CSVs |
| `docs/` | Documentation and reports |
| `requirements.txt` | Python dependency manifest |
| `src/validate_data.py` | Dataset validation script (per PHASE_1_EXECUTION.md Section 2.1) |

## 2. Validation Results

`src/validate_data.py` was executed successfully.

```
=== SHAPE CHECKS ===
  PASS: train shape OK: (77299, 11)
  PASS: test shape OK: (41778, 10)
  PASS: sub has 2 cols OK

=== COLUMN CHECKS ===
  PASS: train columns OK
  PASS: test columns OK
  PASS: sub columns OK

=== TARGET CHECKS ===
  PASS: demand in train
  PASS: demand absent from test
  PASS: no nulls in demand
  PASS: demand >= 0
  PASS: demand <= 1.0

=== NULL CHECKS ===
  PASS: RoadType nulls=600
  PASS: Temperature nulls=2495
  PASS: Weather nulls=797

=== DUPLICATE CHECKS ===
  PASS: no duplicate rows in train
  PASS: no duplicate rows in test

=== INDEX CHECKS ===
  PASS: test Index starts at 0
  PASS: test Index ends at 41777
  PASS: test Index all unique

=== TEMPORAL STRUCTURE ===
  PASS: train days=[48,49]
  PASS: test day=[49]
  PASS: temporal split OK (train day49 max_hour=2, test min_hour=2)

=== GEOHASH CHECKS ===
  PASS: all geohashes same length
  PASS: geohash length=6
  PASS: unseen geohashes=10

=== TRAIN-TEST LEAKAGE CHECK ===
  PASS: zero row overlap between train and test

========================================
ALL CHECKS PASSED
```

**Exit code:** `0`

## 3. Dataset Statistics

| Metric | Train | Test |
|---|---|---|
| Rows | 77,299 | 41,778 |
| Columns | 11 | 10 |
| Target column | `demand` (present) | absent |
| Unique geohashes | 1,249 | 1,190 |
| Unseen test geohashes | — | 10 |
| Days covered | 48, 49 | 49 |
| Duplicate rows | 0 | 0 |

### Target (`demand`) Distribution

| Statistic | Value |
|---|---|
| Mean | 0.0939 |
| Std | 0.1422 |
| Min | ~0.0 |
| 25% | 0.0182 |
| 50% | 0.0478 |
| 75% | 0.1086 |
| Max | 1.0000 |
| Skewness | 3.7285 |
| Kurtosis | 17.332 |

### Null Counts

| Column | Train Nulls | Test Nulls |
|---|---|---|
| `RoadType` | 600 | 324 |
| `Temperature` | 2,495 | 1,349 |
| `Weather` | 797 | 431 |

### Unseen Test Geohashes (10)

`qp08ch`, `qp08g4`, `qp091d`, `qp091n`, `qp0965`, `qp09j5`, `qp09tv`, `qp09vh`, `qp09y0`, `qp0dn1`

### Temporal Split Confirmation

- Train Day 49 maximum hour: **2**
- Test minimum hour: **2**
- Zero row overlap between train and test on `(geohash, day, timestamp)`.

## 4. Errors Encountered

No errors were encountered during Checkpoint 1 execution.

## 5. Fixes Applied

No fixes were required. All paths in `validate_data.py` (`data/raw/train.csv`, `data/raw/test.csv`, `data/raw/sample_submission.csv`) resolved correctly after moving the datasets from the repository root into `data/raw/`.

## 6. Checkpoint 1 Pass Confirmation

**Status: PASSED**

- All required folders created.
- Datasets placed correctly in `data/raw/`.
- `requirements.txt` created with necessary dependencies.
- `src/validate_data.py` created exactly per specification.
- All validation checks passed with exit code 0.
- No path issues, no data leakage detected, no duplicate rows, all shapes and null counts match README expectations.

**Next steps (post-Checkpoint 1, not executed yet):**
- Validate README assumptions (`src/validate_readme_assumptions.py`)
- Run EDA (`src/run_eda.py`)
- Build baseline features and models
- Execute TimeSeriesSplit validation

*Report generated: 2026-05-30*
