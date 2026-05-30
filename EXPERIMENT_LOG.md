# Experiment Log — Flipkart Gridlock 2.0

> One row per experiment. Never delete entries. Add notes column honestly.

| # | Date | Description | Features Used | Model | CV R² (mean±std) | LB Score | CV-LB Gap | Notes |
|---|---|---|---|---|---|---|---|---|
| 001 | Day 1 | RoadType mean baseline | roadtype_filled | MeanEncoder | — | — | — | Reference point only |
| 002 | Day 1 | Global mean baseline | none | GlobalMean | — | — | — | Sanity check, expect ~0 |
| 003 | Day 1 | EDA + Assumption Validation | all raw features | N/A | — | — | — | 23/23 assumptions confirmed. Key signals: geohash×hour R²=0.948, RoadType R²=0.75, NumberofLanes strong split, Temperature corr=0.0031, Weather range<0.005. Distribution shift: test hours 2-13 only. 10 unseen geohashes. |
| 004 | Day 1 | Dummy global mean baseline | none | DummyRegressor | — | — | — | Train R²=0.00. Sanity check passed. sub_v1_dummy.csv generated. |
| 005 | Day 1 | RoadType mean encoder baseline | roadtype_filled | MeanEncoder | — | — | — | Train R²=75.11. Highway=0.609, Street=0.273, Residential=0.057. Strong standalone signal. sub_v2_roadtype_mean.csv generated. Recommended first LB upload. |
| 006 | Day 1 | LightGBM basic (in-sample) | BASELINE_FEATURES + geohash_enc + prefix5_enc + prefix4_enc | LightGBM | — | — | — | Train R²=91.77 (in-sample, inflated). Top feature: geohash_enc (19311). sub_v3_lgbm_basic.csv generated. NOT for upload — in-sample score unreliable. |
| 007 | Day 1 | LightGBM basic (TimeSeriesSplit CV) | BASELINE_FEATURES + geohash_enc + prefix5_enc + prefix4_enc | LightGBM | 80.09 ± 5.34 | — | — | 5-fold CV: [82.14, 84.27, 86.43, 72.87, 74.75]. OOF R²=81.74. Folds 4-5 weaker (~73-74) likely due to hours 14-23 distribution shift. No temporal leakage detected. sub_v4_lgbm_cv.csv generated. Best current submission for upload. |

---
*Add new rows below. Never edit past rows.*
