# src/baseline_models.py
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, "src")
from utils import set_seed, r2_score_scaled
from features import build_baseline_features, BASELINE_FEATURES
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score
import lightgbm as lgb
import warnings

warnings.filterwarnings("ignore")

set_seed(42)

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")
sub = pd.read_csv("data/raw/sample_submission.csv")

tr_fe, te_fe = build_baseline_features(train, test)

TARGET = "demand"
y_train = tr_fe[TARGET].values
X_train = tr_fe[BASELINE_FEATURES]
X_test = te_fe[BASELINE_FEATURES]

os.makedirs("submissions", exist_ok=True)
os.makedirs("predictions/test", exist_ok=True)

# ─────────────────────────────────────────────────────────────
# MODEL 1: Dummy Regressor (global mean)
# ─────────────────────────────────────────────────────────────
print("\n=== MODEL 1: DUMMY (GLOBAL MEAN) ===")
dummy = DummyRegressor(strategy="mean")
dummy.fit(X_train, y_train)
dummy_preds_train = dummy.predict(X_train)
dummy_preds_test = dummy.predict(X_test)
score_dummy = r2_score_scaled(y_train, dummy_preds_train)
print(f"Train R² score: {score_dummy:.4f}  (expected ~0)")

sub_dummy = pd.DataFrame({"Index": te_fe["Index"], "demand": dummy_preds_test})
sub_dummy.to_csv("submissions/sub_v1_dummy.csv", index=False)
assert sub_dummy.shape == (41778, 2), f"Wrong shape: {sub_dummy.shape}"
assert list(sub_dummy.columns) == ["Index", "demand"], (
    f"Wrong cols: {list(sub_dummy.columns)}"
)
print("sub_v1_dummy.csv saved and validated")

# ─────────────────────────────────────────────────────────────
# MODEL 2: RoadType Mean Encoding Baseline
# ─────────────────────────────────────────────────────────────
print("\n=== MODEL 2: ROADTYPE MEAN ENCODING ===")
rt_mean_map = tr_fe.groupby("RoadType_filled")[TARGET].mean().to_dict()
global_mean = y_train.mean()

rt_train_preds = tr_fe["RoadType_filled"].map(rt_mean_map).fillna(global_mean).values
rt_test_preds = te_fe["RoadType_filled"].map(rt_mean_map).fillna(global_mean).values

score_rt = r2_score_scaled(y_train, rt_train_preds)
print(f"Train R² score: {score_rt:.4f}  (expected ~74.9 on train)")
print(f"  Highway mean   : {rt_mean_map.get('Highway', 'N/A'):.4f}")
print(f"  Street mean    : {rt_mean_map.get('Street', 'N/A'):.4f}")
print(f"  Residential mean: {rt_mean_map.get('Residential', 'N/A'):.4f}")

sub_rt = pd.DataFrame({"Index": te_fe["Index"], "demand": rt_test_preds})
sub_rt.to_csv("submissions/sub_v2_roadtype_mean.csv", index=False)
assert sub_rt.shape == (41778, 2)
assert list(sub_rt.columns) == ["Index", "demand"]
print("sub_v2_roadtype_mean.csv saved and validated")

# ─────────────────────────────────────────────────────────────
# MODEL 3: Basic LightGBM (no OOF encoding yet)
# ─────────────────────────────────────────────────────────────
print("\n=== MODEL 3: BASIC LIGHTGBM ===")

# Encode geohash/prefix as label-encoded integers for LightGBM
from sklearn.preprocessing import LabelEncoder

lgbm_features = BASELINE_FEATURES + ["geohash_enc", "prefix5_enc", "prefix4_enc"]

tr_fe["geohash_enc"] = LabelEncoder().fit_transform(tr_fe["geohash"])
prefix5_le = LabelEncoder().fit(pd.concat([tr_fe["prefix5"], te_fe["prefix5"]]))
prefix4_le = LabelEncoder().fit(pd.concat([tr_fe["prefix4"], te_fe["prefix4"]]))
geohash_le = LabelEncoder().fit(pd.concat([tr_fe["geohash"], te_fe["geohash"]]))

tr_fe["geohash_enc"] = geohash_le.transform(tr_fe["geohash"])
te_fe["geohash_enc"] = geohash_le.transform(te_fe["geohash"])
tr_fe["prefix5_enc"] = prefix5_le.transform(tr_fe["prefix5"])
te_fe["prefix5_enc"] = prefix5_le.transform(te_fe["prefix5"])
tr_fe["prefix4_enc"] = prefix4_le.transform(tr_fe["prefix4"])
te_fe["prefix4_enc"] = prefix4_le.transform(te_fe["prefix4"])

X_lgbm_train = tr_fe[lgbm_features]
X_lgbm_test = te_fe[lgbm_features]

params_basic = {
    "objective": "regression",
    "metric": "rmse",
    "num_leaves": 127,
    "learning_rate": 0.05,
    "n_estimators": 500,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

model_lgbm = lgb.LGBMRegressor(**params_basic)
model_lgbm.fit(X_lgbm_train, y_train)

lgbm_train_preds = model_lgbm.predict(X_lgbm_train)
lgbm_test_preds = model_lgbm.predict(X_lgbm_test)

score_lgbm = r2_score_scaled(y_train, lgbm_train_preds)
print(f"Train R² score (in-sample): {score_lgbm:.4f}")
print("NOTE: In-sample train score is not the true CV score. See Section 7 for CV.")

# Clip predictions to valid range
lgbm_test_preds = np.clip(lgbm_test_preds, 0.0, 1.0)

sub_lgbm = pd.DataFrame({"Index": te_fe["Index"], "demand": lgbm_test_preds})
sub_lgbm.to_csv("submissions/sub_v3_lgbm_basic.csv", index=False)
assert sub_lgbm.shape == (41778, 2)
assert list(sub_lgbm.columns) == ["Index", "demand"]
assert sub_lgbm["demand"].isnull().sum() == 0
print("sub_v3_lgbm_basic.csv saved and validated")

# Feature importance
fi = pd.DataFrame(
    {"feature": lgbm_features, "importance": model_lgbm.feature_importances_}
).sort_values("importance", ascending=False)
print("\nTop 10 Feature Importances:")
print(fi.head(10).to_string(index=False))
fi.to_csv("docs/lgbm_basic_feature_importance.csv", index=False)

print("\n=== ALL BASELINES COMPLETE ===")
print(f"Model 1 (Dummy Mean)        : train R²={score_dummy:.2f}")
print(f"Model 2 (RoadType Mean)     : train R²={score_rt:.2f}")
print(f"Model 3 (LightGBM basic)    : train R²={score_lgbm:.2f}  [in-sample, not CV]")
print("\nNext step: Run Section 7 to get true CV scores.")
