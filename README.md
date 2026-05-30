# Flipkart Gridlock 2.0 — Traffic Demand Prediction
### Master Project Documentation | Single Source of Truth

> **Competition:** Flipkart Grid ML Challenge  
> **Task:** Predict traffic demand at geospatial-temporal points  
> **Metric:** `max(0, 100 × R²)`  
> **Target Leaderboard Position:** Top 50  
> **Dataset:** 77,299 train rows | 41,778 test rows | 10 features

---

## Phase 1 Progress

| Milestone | Status |
|---|---|
| Dataset Validation | ✅ Complete |
| EDA | ✅ Complete |
| Assumption Validation | ✅ Complete (23/23 passed) |
| Baseline Modeling | ✅ Complete |
| TimeSeriesSplit CV | ✅ Complete |
| Submission Generation | ✅ Complete (4/4 valid) |

### Confirmed Assumptions
- Train rows: 77,299 | Test rows: 41,778 | Columns correct
- Temporal holdout confirmed: Train Day 49 ends at hour 2, Test starts at hour 2
- Zero row overlap between train and test on (geohash, day, timestamp)
- 10 unseen geohashes in test (expected)
- RoadType nulls: 600 | Temperature nulls: 2,495 | Weather nulls: 797
- RoadType 100% recoverable from geohash mode (443/443 null geohashes recoverable)
- Demand skewness: 3.73 | min > 0 | max = 1.0

### Rejected Assumptions
- None. All 23 README assumptions validated successfully.

### Key Findings
- **Dominant signal:** `geohash × hour` interaction explains **94.8%** of training variance (R² = 0.948)
- **RoadType mean encoder** scores **74.9 R²** — strong standalone signal
- **NumberofLanes** carries strong independent signal: lanes 4-5 have mean demand ~0.60 vs lanes 1-3 ~0.08
- **LargeVehicles** shows clear split: Allowed ~0.13 vs Not Allowed ~0.07
- **Temperature-demand correlation:** 0.0031 (near-zero standalone)
- **Weather:** near-identical demand across all categories (range < 0.005)
- **Demand distribution:** highly right-skewed (skewness 3.73), 72.7% of records have demand < 0.1
- **Train hours:** 0-23 | **Test hours:** 2-13 only (distribution shift risk for hours 14-23)

### Data Quality Observations
- No duplicate rows in train or test
- No nulls in target `demand`
- All geohashes are 6 characters, share `qp0` prefix
- 6 unique prefix-4 values, 56 unique prefix-5 values
- RoadType nulls perfectly recoverable from geohash mode

### Top 10 Feature Candidates
1. `geohash × hour` interaction (R² ~0.948) — MUST be OOF encoded
2. `RoadType` mean (R² ~0.75)
3. `NumberofLanes` (strong categorical split)
4. `geohash` mean alone (R² ~0.69)
5. `RoadType × hour` interaction (R² ~0.7545)
6. `LargeVehicles` (Allowed vs Not Allowed)
7. `hour` / time-of-day buckets
8. `geohash_prefix5` / `geohash_prefix4` aggregations
9. `is_highway` binary
10. `Temperature` / `Weather` (low standalone, possible interaction value only)

### Risks Discovered
- **Temporal leakage risk:** KFold is invalid; must use TimeSeriesSplit sorted by day+hour
- **Distribution shift:** Test only covers hours 2-13; hours 14-23 exist only in train
- **Unseen geohashes:** 10 geohashes in test not present in train (requires prefix5 → prefix4 → hour → global fallback)
- **OOF encoding leakage:** Computing `geohash × hour` mean on full train and applying to same rows would leak target; must compute per-fold

### Baseline Model Results

| Model | Train R² (in-sample) | CV R² (mean±std) | OOF R² | Submission File |
|---|---|---|---|---|
| Dummy (global mean) | 0.00 | — | — | `submissions/sub_v1_dummy.csv` |
| RoadType Mean Encoder | 75.11 | — | — | `submissions/sub_v2_roadtype_mean.csv` |
| LightGBM Basic | 91.77 | — | — | `submissions/sub_v3_lgbm_basic.csv` |
| LightGBM Basic (CV) | — | **80.09 ± 5.34** | **81.74** | `submissions/sub_v4_lgbm_cv.csv` |

**CV Fold Scores:** [82.14, 84.27, 86.43, 72.87, 74.75]

**Top 10 Feature Importances (Basic LightGBM):**

| Rank | Feature | Importance |
|---|---|---|
| 1 | `geohash_enc` | 19,311 |
| 2 | `Temperature_filled` | 16,494 |
| 3 | `timestamp_numeric` | 8,027 |
| 4 | `prefix5_enc` | 3,776 |
| 5 | `hour` | 2,966 |
| 6 | `hour_sin` | 2,693 |
| 7 | `hour_cos` | 2,505 |
| 8 | `NumberofLanes` | 2,351 |
| 9 | `minute` | 1,707 |
| 10 | `roadtype_enc` | 927 |

**Key Observations:**
- CV R² (80.09) is honest; in-sample train R² (91.77) is inflated by leakage — ignore in-sample scores
- Fold 3 scored highest (86.43); Folds 4-5 dropped to ~73-74, likely due to distribution shift (hours 14-23 only in early train)
- `geohash_enc` is the dominant feature by far; `Temperature_filled` ranked high likely because it correlates with geohash clusters
- **Best submission to upload first:** `sub_v2_roadtype_mean.csv` (known ~75 train R², gives real LB reference)
- **Best CV-based submission:** `sub_v4_lgbm_cv.csv` (80.09 mean CV R²)

### Recommended Next Steps
1. Build `geohash × hour` OOF target encoding pipeline with strict fold discipline (expected +10–15 R²)
2. Implement fallback hierarchy for unseen test geohashes: prefix5×hour → prefix4×hour → hour mean → global mean
3. Test log1p target transform in CV to address right-skewness
4. Address Fold 4-5 performance drop — investigate distribution shift in late hours
5. Add `NumberofLanes` interactions and `LargeVehicles` as stronger features
6. Do not prioritize Temperature or Weather standalone features — confirmed near-zero signal

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Objectives](#3-objectives)
4. [Dataset Overview](#4-dataset-overview)
5. [Critical Data Findings from EDA](#5-critical-data-findings-from-eda)
6. [Solution Strategy](#6-solution-strategy)
7. [Feature Engineering Strategy](#7-feature-engineering-strategy)
8. [Modeling Strategy](#8-modeling-strategy)
9. [Validation Strategy](#9-validation-strategy)
10. [Ensemble Strategy](#10-ensemble-strategy)
11. [Project Architecture](#11-project-architecture)
12. [Folder Structure](#12-folder-structure)
13. [Development Roadmap](#13-development-roadmap)
14. [Documentation Files](#14-documentation-files)
15. [Key Risks](#15-key-risks)
16. [Success Metrics](#16-success-metrics)
17. [Expected Deliverables](#17-expected-deliverables)

---

## 1. Project Overview

This project solves the Flipkart Gridlock 2.0 ML challenge: predicting traffic demand across urban geospatial points at specific timestamps. The solution is a geospatial-temporal tabular regression pipeline built on gradient boosted trees, with feature engineering centered on the interaction of location (geohash) and time (hour) — the single most dominant signal in the dataset.

**Core insight from EDA:** The combination of geohash × hour alone explains **94.8% of training variance**. The entire modeling effort is focused on encoding this interaction accurately under a confirmed temporal holdout constraint.

---

## 2. Problem Statement

Cities are leveraging AI to understand travel demand patterns and predict congestion. The task is to predict the `demand` variable (normalized traffic demand, range: 0–1) for 41,778 test records given 10 features describing location, time, road infrastructure, and weather.

**Evaluation metric:**
```
score = max(0, 100 × R²(actual, predicted))
```
A perfect model scores 100. A model worse than predicting the mean scores 0.

---

## 3. Objectives

| Priority | Objective |
|---|---|
| P0 | Achieve leaderboard score ≥ 85 (estimated Top 50 threshold) |
| P1 | Correct temporal CV — no data leakage in validation |
| P2 | Encode geohash × hour interaction with OOF discipline |
| P3 | Recover all imputable null values before model training |
| P4 | Produce reproducible, clean, submittable pipeline |

---

## 4. Dataset Overview

### File Summary

| File | Rows | Columns | Notes |
|---|---|---|---|
| `train.csv` | 77,299 | 11 | Includes target `demand` |
| `test.csv` | 41,778 | 10 | No target column |
| `sample_submission.csv` | 5 | 2 | Index + demand format |

### Column Reference

| Column | Type | Nulls (Train) | Nulls (Test) | Notes |
|---|---|---|---|---|
| `Index` | int | 0 | 0 | Row identifier |
| `geohash` | str | 0 | 0 | 6-char, all qp0xxx prefix |
| `day` | int | 0 | 0 | Values: 48 or 49 only |
| `timestamp` | str | 0 | 0 | Format H:MM, 15-min intervals |
| `RoadType` | str | 600 | 324 | Residential/Highway/Street |
| `NumberofLanes` | int | 0 | 0 | Range: 1–5 |
| `LargeVehicles` | str | 0 | 0 | Allowed / Not Allowed |
| `Landmarks` | str | 0 | 0 | Yes / No |
| `Temperature` | float | 2,495 | 1,349 | Range: -15°C to 48°C |
| `Weather` | str | 797 | 431 | Sunny/Rainy/Foggy/Snowy |
| `demand` | float | 0 | absent | TARGET, range: 0–1 |

---

## 5. Critical Data Findings from EDA

These findings were derived from actual data analysis and directly drive all strategic decisions.

### 5.1 Temporal Structure — CONFIRMED TEMPORAL HOLDOUT

```
Train: Day 48 (all 24 hours) + Day 49 (hours 0:00–2:00 only)
Test:  Day 49 (hours 2:15–13:00 only)
Zero timestamp overlap. Zero row overlap between train and test.
```

**Implication:** The test set is a pure temporal future holdout. KFold cross-validation is invalid. TimeSeriesSplit (sorted by day + hour) is the only correct CV approach. Teams using KFold will see inflated local CV vs actual leaderboard scores.

### 5.2 Signal Strength Hierarchy — MEASURED ON ACTUAL DATA

| Feature Combination | Train R² | Score Equivalent |
|---|---|---|
| Global mean only | ~0.00 | ~0 |
| RoadType mean alone | 0.7485 | 74.9 |
| geohash mean alone | 0.6943 | 69.4 |
| RoadType × hour mean | 0.7545 | 75.5 |
| **geohash × hour mean** | **0.9482** | **94.8** |

The geohash × hour interaction is the dominant signal. Everything else is marginal improvement around this core.

### 5.3 Demand Distribution

- Highly right-skewed: skewness = 3.73, kurtosis = 17.33
- Median: 0.048, Mean: 0.094 — majority of points are low-demand
- 72.7% of records have demand < 0.1
- 97.5% of records have demand < 0.5
- Only 0.76% of records have demand = 1.0 (maximum saturation)

### 5.4 Geohash Structure

- All 1,249 train geohashes are 6 characters, all share qp0 prefix
- Only 6 unique prefix-4 values: qp02, qp03, qp06, qp08, qp09, qp0d
- 56 unique prefix-5 values
- Only 10 geohashes in test are unseen in train (0.8% of test rows at risk)
- Fallback hierarchy prefix5 → prefix4 → hour mean covers all unseen cases

### 5.5 RoadType Is the Strongest Raw Feature

| RoadType | Mean Demand |
|---|---|
| Highway | 0.611 |
| Street | 0.273 |
| Residential | 0.057 |
| Missing (NaN) | 0.098 |

A simple RoadType mean encoder scores ~74.9 R² on train. This is your Day 1 leaderboard reference.

### 5.6 Null Recovery Strategy

| Column | Nulls (Train) | Recovery |
|---|---|---|
| `RoadType` | 600 | 100% recoverable from geohash mode |
| `Temperature` | 2,495 | Fill from geohash median |
| `Weather` | 797 | Fill from geohash mode |

All 443 null-RoadType geohashes have a known mode in other train rows — complete recovery without imputation assumptions.

### 5.7 Weather Has Negligible Standalone Signal

Demand by weather: Sunny=0.094, Rainy=0.094, Foggy=0.093, Snowy=0.093. Near-identical. Weather only gains predictive power in interaction with RoadType or hour.

### 5.8 Temperature Has Near-Zero Correlation With Demand

Pearson correlation: 0.0031. Treat as low-priority feature. Useful only as interaction.

### 5.9 Test Hour Range Is Narrower Than Train

Train hours: 0–23. Test hours: 2–13 only. Hours 14–23 exist only in train. Features must be stable across this distribution shift.

### 5.10 NumberofLanes Is NOT Constant Per Geohash

1,204 of 1,249 geohashes have multiple lane count values — this column varies within locations and carries independent signal.

---

## 6. Solution Strategy

### 6.1 Selected Approach

**Geospatial-Temporal OOF Target Encoding + LightGBM Ensemble**

The data shows geohash × hour explains 94.8% of variance. The test set is temporally future, so this interaction must be encoded via Out-of-Fold (OOF) target encoding — computing mean demand per (geohash, hour) from held-out folds only. LightGBM is the primary model with CatBoost and XGBoost added for ensemble diversity.

### 6.2 Why Alternative Approaches Were Rejected

| Approach | Reason Rejected |
|---|---|
| KFold cross-validation | Confirmed temporal holdout — inflates CV score by estimated 5–15 R² |
| Raw geohash one-hot encoding | 1,249 unique values → sparse, high-dim, poor GBM performance |
| Weather/Temperature as primary features | Near-zero standalone signal confirmed by data |
| Neural networks | Insufficient data and 7-day window too tight |
| Stacking as primary ensemble | Marginal gain over blending; high complexity cost |

### 6.3 Expected Score by Stage

| Stage | Expected LB Score |
|---|---|
| RoadType mean baseline | 65–70 |
| LightGBM + basic features | 75–82 |
| + geohash×hour OOF encoding | 82–88 |
| + Optuna tuning | 86–91 |
| + 3-model blend | 88–93 |

---

## 7. Feature Engineering Strategy

All features derived only from existing columns. No external data.

### 7.1 Time Features (High Impact)

| Feature | Derivation | Impact |
|---|---|---|
| `hour` | timestamp.split(':')[0] | Very High |
| `minute` | timestamp.split(':')[1] | Low |
| `time_of_day` | Bucket: night/morning/afternoon/evening | Medium |
| `is_rush_hour` | hour in {7,8,9,10,11,12,13} | Medium |
| `hour_sin` / `hour_cos` | Cyclic encoding (2π/24) | Medium |
| `timestamp_numeric` | hour×60 + minute | Medium |

Note: `day` has only 2 values (48, 49) — treat as binary flag, not ordinal.

### 7.2 Geospatial Features (High Impact)

| Feature | Derivation | Impact |
|---|---|---|
| `lat` / `lon` | pygeohash decode | Medium |
| `geohash_prefix4` | geohash[:4] — 6 unique values | Medium |
| `geohash_prefix5` | geohash[:5] — 56 unique values | High |
| `geo_cluster` | KMeans(n=20) on lat/lon | Low-Medium |

### 7.3 Road Features (High Impact via RoadType)

| Feature | Derivation | Impact |
|---|---|---|
| `roadtype_filled` | Fill nulls from geohash mode | Very High |
| `roadtype_encoded` | Label encode | High |
| `is_highway` | Binary: RoadType == 'Highway' | High |
| `capacity_score` | NumberofLanes × roadtype_encoded | Medium |

### 7.4 OOF Target Encoding Features (CRITICAL — Must Be OOF)

These are computed inside cross-validation folds only. Never compute on full train and apply to same rows.

| Feature | Group Key | Impact |
|---|---|---|
| `geo_hour_mean_demand` | (geohash, hour) | Very High |
| `geo_hour_std_demand` | (geohash, hour) | High |
| `geo_mean_demand` | geohash | High |
| `roadtype_hour_mean` | (RoadType, hour) | Medium |
| `prefix5_hour_mean` | (prefix5, hour) | Medium |
| `prefix4_hour_mean` | (prefix4, hour) | Medium (fallback) |

Fallback for unseen test geohashes: prefix5×hour → prefix4×hour → hour mean → global mean.

### 7.5 Weather Features (Low–Medium Impact)

| Feature | Derivation | Impact |
|---|---|---|
| `weather_filled` | Fill nulls from geohash mode | Medium |
| `weather_encoded` | Label encode | Low |
| `temp_filled` | Fill from geohash median | Low |
| `is_bad_weather` | Binary: Rainy OR Snowy OR Foggy | Low |

---

## 8. Modeling Strategy

### Model Rankings

| Rank | Model | Rationale |
|---|---|---|
| 1 | LightGBM | Fastest, best with OOF-encoded features, leaf-wise growth |
| 2 | CatBoost | Native categorical handling; built-in ordered target encoding |
| 3 | XGBoost | Ensemble diversity via different regularization path |
| 4 | HistGradientBoosting | Backup with native NaN handling |
| 5 | Linear/Ridge | Meta-learner in stack only |

### LightGBM Optuna Search Ranges

```
num_leaves:         100–400
learning_rate:      0.02–0.15 (log scale)
n_estimators:       500–3000
min_child_samples:  10–100
subsample:          0.6–1.0
colsample_bytree:   0.5–1.0
reg_alpha:          1e-3–10 (log scale)
reg_lambda:         1e-3–10 (log scale)
```

### Target Transform

Skewness = 3.73. Test log1p(demand) training vs raw training. Use whichever gives higher CV R². Reverse with expm1 before submission. Clip predictions to [0, 1].

---

## 9. Validation Strategy

### CV Method: TimeSeriesSplit (MANDATORY)

**Rationale:** Test set is a confirmed temporal future holdout. Train ends at Day 49/02:00. Test starts at Day 49/02:15. No row overlap.

KFold allows future rows to inform past-row predictions — invalid here. Estimated inflation: 5–15 R² points over true leaderboard score.

**Implementation:**
```python
train_sorted = train.sort_values(['day', 'hour', 'minute'])
tscv = TimeSeriesSplit(n_splits=5)
```

**Monitoring:**
- Target: mean CV R² within ±3 points of LB score
- Std across folds should be < 3.0 R²
- If CV >> LB: audit every feature for train-set contamination

---

## 10. Ensemble Strategy

### Stage 1 — Baseline (Day 1)
RoadType mean encoder. Submits to leaderboard immediately. Reference point only.

### Stage 2 — Strong Single Model (Days 2–4)
LightGBM with full OOF feature set + Optuna tuning. Target: 86–91 R².

### Stage 3 — Diversity Blend (Days 5–6)
```
final = w1 × lgbm + w2 × catboost + w3 × xgboost
Optimize weights via scipy.optimize on OOF predictions
```
Expected gain: +1–3 R² over best single model.

### Stage 4 — Stacking (Day 6, only if Stage 3 ≥ 88 and time allows)
L0: LightGBM, CatBoost, XGBoost OOF predictions
L1: Ridge regression
Expected gain: +0.5–1.5 R². High effort — prioritize only if ahead of schedule.

---

## 11. Project Architecture

```
RAW DATA (train.csv, test.csv)
          │
    PREPROCESSING
    • Parse timestamp → hour, minute
    • Fill RoadType from geohash mode (100% recoverable)
    • Fill Temperature from geohash median
    • Fill Weather from geohash mode
    • Decode geohash → lat, lon, prefix4, prefix5
          │
    FEATURE ENGINEERING
    • Time: hour, is_rush_hour, hour_sin/cos, time_of_day
    • Geo: lat, lon, prefix4, prefix5, geo_cluster
    • Road: roadtype_encoded, is_highway, capacity_score
    • OOF: geo×hour mean/std, geo mean, roadtype×hour mean
    • Weather: weather_encoded, is_bad_weather, temp_bucket
          │
    CROSS-VALIDATION (TimeSeriesSplit, n=5)
    Sort by day + hour. Each fold: earlier rows train, later rows validate.
    OOF encodings computed fresh per fold.
          │
    MODEL TRAINING
    Primary:   LightGBM (Optuna-tuned, 100 trials)
    Secondary: CatBoost
    Tertiary:  XGBoost
    → Each produces OOF train predictions + test predictions
          │
    ENSEMBLING
    Blend: optimized weights on OOF predictions
    Optional: Ridge stack (L0 OOF preds → L1 Ridge)
          │
    PREDICTION EXPORT
    expm1(predictions) if log-transformed
    Clip to [0, 1]
    Format: Index, demand (41,778 × 2)
          │
    SUBMISSION
    predictions.csv + notebook.ipynb + approach.txt → submission.zip
```

---

## 12. Folder Structure

```
flipkart_gridlock/
│
├── README.md                      ← Master documentation (this file)
│
├── data/
│   ├── raw/
│   │   ├── train.csv              ← Original, never modified
│   │   ├── test.csv               ← Original, never modified
│   │   └── sample_submission.csv
│   └── processed/
│       ├── train_features.pkl     ← Engineered feature matrix
│       └── test_features.pkl      ← Engineered feature matrix
│
├── notebooks/
│   ├── 01_eda.ipynb               ← Exploratory analysis, signal discovery
│   ├── 02_features.ipynb          ← Feature engineering development
│   ├── 03_baseline.ipynb          ← Quick submissions, reference scores
│   ├── 04_lgbm_tuning.ipynb       ← LightGBM Optuna tuning
│   ├── 05_catboost.ipynb          ← CatBoost training
│   ├── 06_ensemble.ipynb          ← Blending and stacking
│   └── 07_final_pipeline.ipynb    ← Clean E2E reproducible pipeline
│
├── src/
│   ├── features.py                ← All feature engineering functions
│   ├── oof_encoding.py            ← OOF target encoding + fallback hierarchy
│   ├── models.py                  ← Model wrappers and training functions
│   ├── ensemble.py                ← Blending and stacking logic
│   ├── validation.py              ← CV strategy and score tracking
│   └── utils.py                   ← IO helpers, config, seed setting
│
├── models/
│   ├── lgbm_fold1.pkl             ← Serialized per-fold models
│   ├── lgbm_fold2.pkl
│   └── catboost_fold1.pkl
│
├── predictions/
│   ├── oof/
│   │   ├── lgbm_oof.npy           ← OOF arrays for ensemble training
│   │   ├── catboost_oof.npy
│   │   └── xgb_oof.npy
│   └── test/
│       ├── lgbm_test.npy
│       ├── catboost_test.npy
│       ├── xgb_test.npy
│       └── ensemble_final.npy
│
├── submissions/
│   ├── sub_v1_baseline.csv
│   ├── sub_v2_lgbm_basic.csv
│   ├── sub_v3_lgbm_oof.csv
│   └── sub_FINAL.csv
│
├── docs/
│   ├── PHASE_1.md
│   ├── PHASE_2.md
│   ├── PHASE_3.md
│   ├── EXPERIMENT_LOG.md
│   ├── MODEL_RESULTS.md
│   └── SUBMISSION_HISTORY.md
│
└── approach.txt
```

**Folder purposes:**
- `data/raw/` — Immutable originals. Never written to after initial download.
- `data/processed/` — Pickled feature matrices. Regenerated from raw if needed.
- `notebooks/` — Numbered sequentially. Each has one responsibility. No cross-dependencies.
- `src/` — Reusable Python functions extracted from notebooks. Enables script-based retraining.
- `models/` — Serialized per-fold models. Enables re-generating predictions without retraining.
- `predictions/oof/` — OOF arrays are the foundation of ensemble training. Must be preserved.
- `predictions/test/` — Per-model test predictions. Combined in ensemble step.
- `submissions/` — Versioned CSVs. Never overwrite; always increment version number.
- `docs/` — All documentation. See Section 14.

---

## 13. Development Roadmap

### Phase 1 — Data Understanding and Baseline
**Purpose:** Confirm all EDA findings on actual data. Deploy a reference submission anchoring leaderboard expectations. Establish the correct CV strategy before any serious model training begins.

### Phase 2 — Feature Engineering and Model Development
**Purpose:** Build the full OOF target encoding pipeline. Extract all meaningful features. Train and validate primary models using TimeSeriesSplit. Establish the CV–LB gap.

### Phase 3 — Optimization, Ensemble, and Final Submission
**Purpose:** Run Optuna hyperparameter tuning. Build diversity ensemble. Analyze prediction errors by geohash and hour. Finalize the best submission and package all deliverables.

---

## 14. Documentation Files

| File | Purpose |
|---|---|
| `README.md` | Master architecture, strategy, EDA findings, decisions. This file. |
| `PHASE_1.md` | Detailed checklist for Phase 1. Day-by-day execution steps. |
| `PHASE_2.md` | Detailed checklist for Phase 2. Feature and model implementation steps. |
| `PHASE_3.md` | Detailed checklist for Phase 3. Tuning, ensemble, submission packaging. |
| `EXPERIMENT_LOG.md` | Every experiment: features, config, CV R², LB R², notes. One row per run. Never delete. |
| `MODEL_RESULTS.md` | Final comparison of all trained models. Config, CV score, LB score, training time. |
| `SUBMISSION_HISTORY.md` | Chronological log of every leaderboard submission. Score, rank, what changed. |

---

## 15. Key Risks

| Risk | Severity | Mitigation |
|---|---|---|
| Using KFold instead of TimeSeriesSplit | Critical | Sort by day+hour before any split; enforce in code |
| OOF encoding leakage | Critical | Compute encodings strictly inside fold masks only |
| CV score >> LB score (>5 R² gap) | High | Audit every feature for train-set contamination |
| Test hours 2–13 vs train hours 0–23 | High | Monitor feature distributions at test-time |
| 10 unseen test geohashes | Medium | Fallback: prefix5 → prefix4 → hour mean → global mean |
| Log-transform reversal mistake | Medium | Validate expm1 applied; clip predictions to [0, 1] |
| Overfitting to day 48 (89.8% of train) | Medium | If LB gap emerges, weight day 49 rows higher |

---

## 16. Success Metrics

| Metric | Target | Notes |
|---|---|---|
| Day 1 leaderboard reference | 65–70 | RoadType mean baseline |
| Phase 2 target | 82–88 | Full feature set, single model |
| Final target | 86–91 | Tuned ensemble, Top 50 |
| Stretch target | 92+ | Near-perfect OOF + aggressive tuning |
| Acceptable CV–LB gap | < 3 R² | Larger gap signals leakage |

---

## 17. Expected Deliverables

### Competition Submission Package

```
submission.zip
├── predictions.csv     ← 41,778 × 2 (Index, demand)
├── notebook.ipynb      ← 07_final_pipeline.ipynb: clean E2E pipeline
└── approach.txt        ← Methodology, features, tools, results summary
```

### What approach.txt Must Contain
- Key EDA findings (temporal holdout confirmation, signal hierarchy)
- Feature engineering rationale with impact estimates
- OOF encoding methodology and leakage prevention
- CV strategy and justification for TimeSeriesSplit
- Ensemble methodology and weight optimization
- Final CV score and leaderboard score

---

## Quick Reference — Key Numbers

```
Train size:           77,299 rows
Test size:            41,778 rows
Geohash unique:       1,249 (train) / 1,190 (test) / 10 unseen
Temporal split:       Train <= Day49/02:00 | Test >= Day49/02:15
Signal benchmark:     geohash×hour alone → 94.8 R² on train
RoadType baseline:    74.9 R² on train (Day 1 LB reference)
Demand skewness:      3.73 (right-skewed, test log1p)
Null recovery:        RoadType 100% | Temp geohash median | Weather geohash mode
CV method:            TimeSeriesSplit(n_splits=5), sorted by day+hour
Target score range:   86–91 R² (Top 50 estimated threshold)
```

---

*Flipkart Gridlock 2.0 | ML Competition | README v1.0*
