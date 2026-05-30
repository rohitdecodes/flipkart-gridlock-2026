# src/validation.py
import pandas as pd
import numpy as np
import sys

sys.path.insert(0, "src")
from utils import set_seed, r2_score_scaled
from features import build_baseline_features, BASELINE_FEATURES
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

set_seed(42)

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")

tr_fe, te_fe = build_baseline_features(train, test)

# ── SORT BY TEMPORAL ORDER ────────────────────────────────────────
tr_fe["hour"] = tr_fe["timestamp"].str.split(":").str[0].astype(int)
tr_fe["minute"] = tr_fe["timestamp"].str.split(":").str[1].astype(int)
tr_fe = tr_fe.sort_values(["day", "hour", "minute"]).reset_index(drop=True)

TARGET = "demand"
y = tr_fe[TARGET].values

# Encode geohash-level features
geohash_le = LabelEncoder().fit(pd.concat([tr_fe["geohash"], te_fe["geohash"]]))
prefix5_le = LabelEncoder().fit(pd.concat([tr_fe["prefix5"], te_fe["prefix5"]]))
prefix4_le = LabelEncoder().fit(pd.concat([tr_fe["prefix4"], te_fe["prefix4"]]))
tr_fe["geohash_enc"] = geohash_le.transform(tr_fe["geohash"])
tr_fe["prefix5_enc"] = prefix5_le.transform(tr_fe["prefix5"])
tr_fe["prefix4_enc"] = prefix4_le.transform(tr_fe["prefix4"])
te_fe["geohash_enc"] = geohash_le.transform(te_fe["geohash"])
te_fe["prefix5_enc"] = prefix5_le.transform(te_fe["prefix5"])
te_fe["prefix4_enc"] = prefix4_le.transform(te_fe["prefix4"])

FEATURES = BASELINE_FEATURES + ["geohash_enc", "prefix5_enc", "prefix4_enc"]
X = tr_fe[FEATURES].values

# ── TIMESERIES SPLIT SETUP ────────────────────────────────────────
N_SPLITS = 5
tscv = TimeSeriesSplit(n_splits=N_SPLITS)

print("=== TIMESERIESSPLIT FOLD STRUCTURE ===")
print(f"Total train rows: {len(tr_fe)}")
print(f"Sorted by: day, hour, minute")
print(f"Number of folds: {N_SPLITS}\n")

fold_info = []
for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    tr_days = tr_fe.iloc[train_idx]["day"]
    val_days = tr_fe.iloc[val_idx]["day"]
    tr_hours = tr_fe.iloc[train_idx]["hour"]
    val_hours = tr_fe.iloc[val_idx]["hour"]
    fold_info.append(
        {
            "fold": fold + 1,
            "train_size": len(train_idx),
            "val_size": len(val_idx),
            "train_day_range": f"{tr_days.min()}@h{tr_hours.min()} – {tr_days.max()}@h{tr_hours.max()}",
            "val_day_range": f"{val_days.min()}@h{val_hours.min()} – {val_days.max()}@h{val_hours.max()}",
            "val_max_hour": val_hours.max(),
            "train_max_hour": tr_hours.max(),
        }
    )
    print(
        f"Fold {fold + 1}: train={len(train_idx)} rows [{fold_info[-1]['train_day_range']}]"
    )
    print(f"         val  ={len(val_idx)} rows [{fold_info[-1]['val_day_range']}]")

# ── LEAKAGE VERIFICATION ──────────────────────────────────────────
print("\n=== LEAKAGE VERIFICATION ===")
leakage_found = False
for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    # Verify all val rows come AFTER all train rows temporally
    train_max_pos = train_idx.max()
    val_min_pos = val_idx.min()
    if val_min_pos <= train_max_pos:
        print(
            f"  FAIL Fold {fold + 1}: val_min_pos={val_min_pos} <= train_max_pos={train_max_pos} — LEAKAGE"
        )
        leakage_found = True
    else:
        print(
            f"  PASS Fold {fold + 1}: val rows all after train rows (val_min={val_min_pos}, train_max={train_max_pos})"
        )

if leakage_found:
    print("\nLEAKAGE DETECTED — STOP. Do not proceed.")
    sys.exit(1)
else:
    print("\nNo temporal leakage in any fold.")

# ── CV TRAINING: BASIC LIGHTGBM ──────────────────────────────────
print("\n=== RUNNING CV: BASIC LIGHTGBM ===")

params = {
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

oof_preds = np.zeros(len(tr_fe))
test_preds = np.zeros(len(te_fe))
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(period=-1),
        ],
    )

    val_pred = model.predict(X_val)
    oof_preds[val_idx] = val_pred
    test_preds += model.predict(te_fe[FEATURES].values) / N_SPLITS

    fold_r2 = r2_score_scaled(y_val, val_pred)
    fold_scores.append(fold_r2)
    print(
        f"  Fold {fold + 1}: val R²={fold_r2:.4f}  (best_iter={model.best_iteration_})"
    )

# Only compute OOF score on val folds (first fold has no OOF)
# Use all oof_preds where val_idx was set
all_val_idx = np.concatenate([val_idx for _, val_idx in tscv.split(X)])
oof_r2 = r2_score_scaled(y[all_val_idx], oof_preds[all_val_idx])

print(f"\nFold scores     : {[round(s, 2) for s in fold_scores]}")
print(f"Mean CV R²      : {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
print(f"OOF R² (all val): {oof_r2:.4f}")

# ── SAVE OOF + TEST PREDICTIONS ──────────────────────────────────
np.save("predictions/oof/lgbm_basic_oof.npy", oof_preds)
np.save("predictions/test/lgbm_basic_test.npy", np.clip(test_preds, 0.0, 1.0))

# ── CV FOLD VISUALIZATION ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(range(1, N_SPLITS + 1), fold_scores, color="steelblue")
ax.axhline(
    np.mean(fold_scores),
    color="red",
    linestyle="--",
    label=f"mean={np.mean(fold_scores):.2f}",
)
ax.set_xlabel("Fold")
ax.set_ylabel("R² Score")
ax.set_title("CV Fold Scores — Basic LightGBM (TimeSeriesSplit)")
ax.legend()
plt.tight_layout()
plt.savefig("docs/cv_fold_scores.png", dpi=100)
plt.close()
print("\nCV plot saved to docs/cv_fold_scores.png")

# ── GENERATE CV-BASED SUBMISSION ─────────────────────────────────
test_preds_clipped = np.clip(test_preds, 0.0, 1.0)
sub_cv = pd.DataFrame({"Index": te_fe["Index"], "demand": test_preds_clipped})
sub_cv.to_csv("submissions/sub_v4_lgbm_cv.csv", index=False)
assert sub_cv.shape == (41778, 2)
assert sub_cv["demand"].isnull().sum() == 0
print("sub_v4_lgbm_cv.csv saved and validated")

print(f"\n=== CV COMPLETE ===")
print(f"Mean CV R²: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
print(f"OOF R²    : {oof_r2:.4f}")
print(f"NOTE: CV scores on temporal holdout folds. This is your honest estimate.")
print(
    f"NOTE: If LB score >> CV score, you have leakage. If LB << CV, distribution shift."
)
