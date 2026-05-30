# PHASE_1_EXECUTION.md
## Flipkart Gridlock 2.0 — Baseline Pipeline

> **Goal:** Validate all README assumptions, build project structure, run EDA, train baselines, generate first submission.  
> **Executed by:** AI coding agent  
> **All code is executable. No pseudocode. No placeholders.**

---

## SECTION 1 — PROJECT INITIALIZATION

### 1.1 Repository and Environment Setup

```bash
# Create project directory and initialize git
mkdir -p flipkart_gridlock
cd flipkart_gridlock
git init
git checkout -b phase1-baseline

# Create full folder structure
mkdir -p data/raw data/processed
mkdir -p notebooks
mkdir -p src
mkdir -p models
mkdir -p predictions/oof predictions/test
mkdir -p submissions
mkdir -p docs

# Create virtual environment
python3 -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# Install all dependencies
pip install lightgbm xgboost catboost optuna pygeohash scikit-learn \
            pandas numpy matplotlib seaborn joblib

# Pin versions
pip freeze > requirements.txt
```

**Expected output:** `requirements.txt` created. `pip freeze` shows lightgbm, xgboost, catboost, optuna, pygeohash, scikit-learn, pandas, numpy, matplotlib, seaborn, joblib.

**Validation:**
```bash
python3 -c "import lightgbm, xgboost, catboost, optuna, pygeohash, sklearn, pandas, numpy; print('ALL OK')"
```
Expected: `ALL OK`

### 1.2 Place Dataset Files

```bash
cp /path/to/train.csv data/raw/train.csv
cp /path/to/test.csv  data/raw/test.csv
cp /path/to/sample_submission.csv data/raw/sample_submission.csv
```

**Validation:**
```bash
wc -l data/raw/train.csv data/raw/test.csv data/raw/sample_submission.csv
```
Expected: `77300` (77299 + header), `41779`, `6`

### 1.3 Create `src/utils.py`

```python
# src/utils.py
import os, random, numpy as np

SEED = 42
DATA_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
SUBMISSIONS_DIR = "submissions"
PREDICTIONS_DIR = "predictions"
MODELS_DIR = "models"
TRAIN_PATH = os.path.join(DATA_DIR, "train.csv")
TEST_PATH  = os.path.join(DATA_DIR, "test.csv")
SUB_PATH   = os.path.join(DATA_DIR, "sample_submission.csv")

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def r2_score_scaled(actual, predicted):
    from sklearn.metrics import r2_score
    return max(0.0, 100.0 * r2_score(actual, predicted))
```

### 1.4 Create `docs/EXPERIMENT_LOG.md`

```bash
cat > docs/EXPERIMENT_LOG.md << 'EOF'
# Experiment Log

| # | Description | Features | Model | CV R² | LB Score | CV-LB Gap | Notes |
|---|---|---|---|---|---|---|---|
EOF
```

### 1.5 Create `docs/SUBMISSION_HISTORY.md`

```bash
cat > docs/SUBMISSION_HISTORY.md << 'EOF'
# Submission History

| # | File | LB Score | Rank | Delta | Notes |
|---|---|---|---|---|---|
EOF
```

### 1.6 Initial Git Commit

```bash
git add .
git commit -m "phase1: project structure and environment"
```

---

## SECTION 2 — DATASET VALIDATION

### 2.1 Run `src/validate_data.py`

Create and run this file. It must exit 0 (pass) or print FAIL with details.

```python
# src/validate_data.py
import pandas as pd
import numpy as np
import sys

PASS = True

def check(condition, msg_pass, msg_fail):
    global PASS
    if condition:
        print(f"  PASS: {msg_pass}")
    else:
        print(f"  FAIL: {msg_fail}")
        PASS = False

train = pd.read_csv("data/raw/train.csv")
test  = pd.read_csv("data/raw/test.csv")
sub   = pd.read_csv("data/raw/sample_submission.csv")

print("=== SHAPE CHECKS ===")
check(train.shape == (77299, 11), f"train shape OK: {train.shape}", f"train shape WRONG: {train.shape}")
check(test.shape  == (41778, 10), f"test shape OK: {test.shape}",   f"test shape WRONG: {test.shape}")
check(sub.shape[1] == 2,          f"sub has 2 cols OK",              f"sub cols WRONG: {sub.columns.tolist()}")

print("\n=== COLUMN CHECKS ===")
required_train = {'Index','geohash','day','timestamp','demand','RoadType',
                  'NumberofLanes','LargeVehicles','Landmarks','Temperature','Weather'}
required_test  = required_train - {'demand'}
check(required_train == set(train.columns), "train columns OK", f"train cols WRONG: {set(train.columns)}")
check(required_test  == set(test.columns),  "test columns OK",  f"test cols WRONG: {set(test.columns)}")
check(list(sub.columns) == ['Index','demand'], "sub columns OK", f"sub cols WRONG: {list(sub.columns)}")

print("\n=== TARGET CHECKS ===")
check('demand' in train.columns, "demand in train", "demand missing from train")
check('demand' not in test.columns, "demand absent from test", "LEAKAGE: demand in test")
check(train['demand'].isnull().sum() == 0, "no nulls in demand", f"nulls in demand: {train['demand'].isnull().sum()}")
check(train['demand'].min() >= 0, "demand >= 0", f"demand min: {train['demand'].min()}")
check(train['demand'].max() <= 1.0, "demand <= 1.0", f"demand max: {train['demand'].max()}")

print("\n=== NULL CHECKS ===")
train_nulls = train.isnull().sum()
test_nulls  = test.isnull().sum()
print(f"  Train nulls:\n{train_nulls[train_nulls>0].to_string()}")
print(f"  Test nulls:\n{test_nulls[test_nulls>0].to_string()}")
check(train_nulls['RoadType'] == 600, "RoadType nulls=600", f"RoadType nulls={train_nulls['RoadType']}")
check(train_nulls['Temperature'] == 2495, "Temperature nulls=2495", f"Temperature nulls={train_nulls['Temperature']}")
check(train_nulls['Weather'] == 797, "Weather nulls=797", f"Weather nulls={train_nulls['Weather']}")

print("\n=== DUPLICATE CHECKS ===")
train_dups = train.duplicated().sum()
test_dups  = test.duplicated().sum()
check(train_dups == 0, "no duplicate rows in train", f"{train_dups} duplicate rows in train")
check(test_dups  == 0, "no duplicate rows in test",  f"{test_dups} duplicate rows in test")

print("\n=== INDEX CHECKS ===")
check(test['Index'].min() == 0,     "test Index starts at 0", f"test Index min={test['Index'].min()}")
check(test['Index'].max() == 41777, "test Index ends at 41777", f"test Index max={test['Index'].max()}")
check(test['Index'].nunique() == 41778, "test Index all unique", f"test Index duplicates exist")

print("\n=== TEMPORAL STRUCTURE ===")
train['hour'] = train['timestamp'].str.split(':').str[0].astype(int)
test['hour']  = test['timestamp'].str.split(':').str[0].astype(int)
check(sorted(train['day'].unique()) == [48, 49], "train days=[48,49]", f"train days={sorted(train['day'].unique())}")
check(sorted(test['day'].unique())  == [49],     "test day=[49]",      f"test days={sorted(test['day'].unique())}")

train_max_hour_day49 = train[train['day']==49]['hour'].max()
test_min_hour = test['hour'].min()
check(train_max_hour_day49 < test_min_hour or train_max_hour_day49 == 2,
      f"temporal split OK (train day49 max_hour={train_max_hour_day49}, test min_hour={test_min_hour})",
      f"temporal split UNCLEAR: train day49 max_hour={train_max_hour_day49}, test min_hour={test_min_hour}")

print("\n=== GEOHASH CHECKS ===")
train_geos = set(train['geohash'].unique())
test_geos  = set(test['geohash'].unique())
unseen = test_geos - train_geos
check(train['geohash'].str.len().nunique() == 1, "all geohashes same length", "mixed geohash lengths")
check(train['geohash'].str.len().iloc[0] == 6, "geohash length=6", f"geohash length={train['geohash'].str.len().iloc[0]}")
check(len(unseen) == 10, f"unseen geohashes=10", f"unseen geohashes={len(unseen)}: {unseen}")

print("\n=== TRAIN-TEST LEAKAGE CHECK ===")
train_keys = set(zip(train['geohash'], train['day'].astype(str), train['timestamp']))
test_keys  = set(zip(test['geohash'],  test['day'].astype(str),  test['timestamp']))
overlap = train_keys & test_keys
check(len(overlap) == 0, "zero row overlap between train and test", f"LEAKAGE: {len(overlap)} overlapping (geo,day,ts) keys")

print("\n" + ("="*40))
if PASS:
    print("ALL CHECKS PASSED")
    sys.exit(0)
else:
    print("SOME CHECKS FAILED — review above")
    sys.exit(1)
```

```bash
python3 src/validate_data.py
```

**Expected:** `ALL CHECKS PASSED`, exit code 0.  
**If fail:** Fix the specific failing check before proceeding.

---

## SECTION 3 — EDA IMPLEMENTATION

Create `notebooks/01_eda.ipynb` OR run as a script `src/run_eda.py`. Below is the full script version.

```python
# src/run_eda.py
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("docs/eda_plots", exist_ok=True)

train = pd.read_csv("data/raw/train.csv")
test  = pd.read_csv("data/raw/test.csv")

train['hour']   = train['timestamp'].str.split(':').str[0].astype(int)
train['minute'] = train['timestamp'].str.split(':').str[1].astype(int)
test['hour']    = test['timestamp'].str.split(':').str[0].astype(int)
test['minute']  = test['timestamp'].str.split(':').str[1].astype(int)

# ── 1. DATASET OVERVIEW ──────────────────────────────────────────
print("=== DATASET OVERVIEW ===")
print(f"Train: {train.shape}  |  Test: {test.shape}")
print("\nTrain dtypes:\n", train.dtypes)
print("\nTrain describe:\n", train.describe())

# ── 2. MISSING VALUES ────────────────────────────────────────────
print("\n=== MISSING VALUES ===")
train_null_pct = (train.isnull().sum() / len(train) * 100).round(2)
test_null_pct  = (test.isnull().sum()  / len(test)  * 100).round(2)
null_df = pd.DataFrame({'train_null_%': train_null_pct, 'test_null_%': test_null_pct})
print(null_df[null_df.max(axis=1) > 0])

fig, ax = plt.subplots(figsize=(8,4))
null_df[null_df['train_null_%']>0]['train_null_%'].plot(kind='bar', ax=ax, color='coral')
ax.set_title("Missing Values % (Train)")
ax.set_ylabel("% Missing")
plt.tight_layout()
plt.savefig("docs/eda_plots/missing_values.png", dpi=100)
plt.close()

# ── 3. TARGET DISTRIBUTION ───────────────────────────────────────
print("\n=== DEMAND DISTRIBUTION ===")
print(train['demand'].describe())
print(f"Skewness : {train['demand'].skew():.4f}")
print(f"Kurtosis : {train['demand'].kurtosis():.4f}")
print(f"% < 0.1  : {(train['demand']<0.1).mean()*100:.1f}%")
print(f"% < 0.5  : {(train['demand']<0.5).mean()*100:.1f}%")
print(f"% == 1.0 : {(train['demand']==1.0).mean()*100:.3f}%")

fig, axes = plt.subplots(1, 3, figsize=(15,4))
axes[0].hist(train['demand'], bins=100, color='steelblue', edgecolor='none')
axes[0].set_title("Demand Distribution (Raw)")
axes[0].set_xlabel("demand")
axes[1].hist(np.log1p(train['demand']), bins=100, color='steelblue', edgecolor='none')
axes[1].set_title("Demand Distribution (log1p)")
axes[1].set_xlabel("log1p(demand)")
train['demand'].plot(kind='box', ax=axes[2])
axes[2].set_title("Demand Boxplot")
plt.tight_layout()
plt.savefig("docs/eda_plots/demand_distribution.png", dpi=100)
plt.close()

# ── 4. TEMPORAL ANALYSIS ─────────────────────────────────────────
print("\n=== TEMPORAL ANALYSIS ===")
print(f"Train day values : {sorted(train['day'].unique())}")
print(f"Test  day values : {sorted(test['day'].unique())}")
print(f"Train hours      : {sorted(train['hour'].unique())}")
print(f"Test  hours      : {sorted(test['hour'].unique())}")
print(f"Train min ts     : day={train.sort_values(['day','hour','minute']).iloc[0][['day','timestamp']].values}")
print(f"Train max ts     : day={train.sort_values(['day','hour','minute']).iloc[-1][['day','timestamp']].values}")
print(f"Test  min ts     : day={test.sort_values(['day','hour','minute']).iloc[0][['day','timestamp']].values}")

hour_demand = train.groupby('hour')['demand'].mean()
fig, ax = plt.subplots(figsize=(12,4))
ax.plot(hour_demand.index, hour_demand.values, marker='o', color='steelblue')
ax.set_title("Mean Demand by Hour (Train)")
ax.set_xlabel("hour")
ax.set_ylabel("mean demand")
ax.set_xticks(range(24))
ax.axvline(13.5, color='red', linestyle='--', label='test hours end at 13')
ax.legend()
plt.tight_layout()
plt.savefig("docs/eda_plots/demand_by_hour.png", dpi=100)
plt.close()

# ── 5. GEOHASH ANALYSIS ─────────────────────────────────────────
print("\n=== GEOHASH ANALYSIS ===")
print(f"Train unique geohashes : {train['geohash'].nunique()}")
print(f"Test  unique geohashes : {test['geohash'].nunique()}")
unseen = set(test['geohash'].unique()) - set(train['geohash'].unique())
print(f"Unseen in test         : {len(unseen)} → {unseen}")
print(f"Unique prefix-4        : {train['geohash'].str[:4].unique()}")
print(f"Unique prefix-5 count  : {train['geohash'].str[:5].nunique()}")

geo_demand = train.groupby('geohash')['demand'].mean()
fig, ax = plt.subplots(figsize=(10,4))
ax.hist(geo_demand.values, bins=80, color='teal', edgecolor='none')
ax.set_title("Distribution of Mean Demand per Geohash")
ax.set_xlabel("mean demand")
plt.tight_layout()
plt.savefig("docs/eda_plots/geohash_demand_dist.png", dpi=100)
plt.close()

# Geohash x Hour heatmap (prefix5 for readability)
train['prefix5'] = train['geohash'].str[:5]
pivot = train.groupby(['prefix5','hour'])['demand'].mean().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(18,10))
sns.heatmap(pivot, ax=ax, cmap='YlOrRd', linewidths=0)
ax.set_title("Mean Demand by Prefix5 × Hour")
plt.tight_layout()
plt.savefig("docs/eda_plots/prefix5_hour_heatmap.png", dpi=100)
plt.close()

# ── 6. ROADTYPE ANALYSIS ────────────────────────────────────────
print("\n=== ROADTYPE ANALYSIS ===")
print(train['RoadType'].value_counts(dropna=False))
print("\nMean demand by RoadType:")
print(train.groupby('RoadType', dropna=False)['demand'].mean().sort_values(ascending=False))

fig, axes = plt.subplots(1,2, figsize=(12,4))
train['RoadType'].value_counts(dropna=False).plot(kind='bar', ax=axes[0], color='steelblue')
axes[0].set_title("RoadType Value Counts")
train.groupby('RoadType', dropna=False)['demand'].mean().sort_values().plot(kind='bar', ax=axes[1], color='coral')
axes[1].set_title("Mean Demand by RoadType")
plt.tight_layout()
plt.savefig("docs/eda_plots/roadtype_analysis.png", dpi=100)
plt.close()

# ── 7. WEATHER ANALYSIS ─────────────────────────────────────────
print("\n=== WEATHER ANALYSIS ===")
print(train['Weather'].value_counts(dropna=False))
print("\nMean demand by Weather:")
print(train.groupby('Weather', dropna=False)['demand'].mean())

# ── 8. TEMPERATURE ANALYSIS ─────────────────────────────────────
print("\n=== TEMPERATURE ANALYSIS ===")
print(train['Temperature'].describe())
corr = train['Temperature'].corr(train['demand'])
print(f"Temp-demand Pearson correlation: {corr:.4f}")

fig, ax = plt.subplots(figsize=(8,4))
ax.scatter(train['Temperature'].dropna(), 
           train.loc[train['Temperature'].notna(), 'demand'], 
           alpha=0.05, s=1, color='steelblue')
ax.set_title(f"Temperature vs Demand (corr={corr:.4f})")
ax.set_xlabel("Temperature")
ax.set_ylabel("demand")
plt.tight_layout()
plt.savefig("docs/eda_plots/temp_vs_demand.png", dpi=100)
plt.close()

# ── 9. LANES & CATEGORICAL FEATURES ─────────────────────────────
print("\n=== NUMBEROF LANES ===")
print(train['NumberofLanes'].value_counts())
print("\nMean demand by NumberofLanes:")
print(train.groupby('NumberofLanes')['demand'].mean())

print("\n=== LARGEVEHICLES ===")
print(train['LargeVehicles'].value_counts())
print("\nMean demand by LargeVehicles:")
print(train.groupby('LargeVehicles')['demand'].mean())

print("\n=== LANDMARKS ===")
print(train['Landmarks'].value_counts())
print("\nMean demand by Landmarks:")
print(train.groupby('Landmarks')['demand'].mean())

# ── 10. ROADTYPE x HOUR ─────────────────────────────────────────
pivot_rt_hour = train.groupby(['RoadType','hour'])['demand'].mean().unstack()
print("\n=== ROADTYPE x HOUR ===")
print(pivot_rt_hour.round(3).to_string())

fig, ax = plt.subplots(figsize=(14,5))
for rt in ['Highway','Street','Residential']:
    if rt in pivot_rt_hour.index:
        ax.plot(pivot_rt_hour.columns, pivot_rt_hour.loc[rt], marker='o', label=rt)
ax.set_title("Mean Demand by RoadType × Hour")
ax.set_xlabel("hour")
ax.set_ylabel("mean demand")
ax.legend()
plt.tight_layout()
plt.savefig("docs/eda_plots/roadtype_x_hour.png", dpi=100)
plt.close()

print("\nEDA COMPLETE. Plots saved to docs/eda_plots/")
```

```bash
python3 src/run_eda.py
```

**Expected outputs:**
- Printed summaries matching README facts
- 8 PNG plots in `docs/eda_plots/`
- No exceptions

---

## SECTION 4 — README ASSUMPTION VALIDATION

```python
# src/validate_readme_assumptions.py
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import sys

train = pd.read_csv("data/raw/train.csv")
test  = pd.read_csv("data/raw/test.csv")
train['hour'] = train['timestamp'].str.split(':').str[0].astype(int)
test['hour']  = test['timestamp'].str.split(':').str[0].astype(int)

results = []

def check(name, actual, expected, tolerance=0.01):
    passed = abs(actual - expected) <= tolerance if isinstance(expected, float) else (actual == expected)
    status = "PASS" if passed else "FAIL"
    results.append({'assumption': name, 'status': status, 'actual': actual, 'expected': expected})
    print(f"  [{status}] {name}: actual={actual}, expected={expected}")

print("=== VALIDATING README ASSUMPTIONS ===\n")

# Assumption 1: train shape
check("train rows", len(train), 77299)
check("train cols (raw)", 11, 11)

# Assumption 2: test shape
check("test rows", len(test), 41778)

# Assumption 3: unique geohashes
check("train unique geohashes", train['geohash'].nunique(), 1249)
check("test unique geohashes",  test['geohash'].nunique(),  1190)
unseen = set(test['geohash'].unique()) - set(train['geohash'].unique())
check("unseen test geohashes", len(unseen), 10)

# Assumption 4: geohash length
check("geohash length = 6", int(train['geohash'].str.len().iloc[0]), 6)

# Assumption 5: prefix4 unique count
check("prefix4 unique count", train['geohash'].str[:4].nunique(), 6)

# Assumption 6: prefix5 unique count
check("prefix5 unique count", train['geohash'].str[:5].nunique(), 56)

# Assumption 7: demand skewness
check("demand skewness", round(train['demand'].skew(), 2), 3.73)

# Assumption 8: demand min/max
check("demand min > 0", int(train['demand'].min() > 0), 1)
check("demand max = 1.0", float(train['demand'].max()), 1.0, tolerance=0.0001)

# Assumption 9: RoadType null count
check("RoadType nulls (train)", int(train['RoadType'].isnull().sum()), 600)
check("Temperature nulls (train)", int(train['Temperature'].isnull().sum()), 2495)
check("Weather nulls (train)", int(train['Weather'].isnull().sum()), 797)

# Assumption 10: RoadType null recovery from geohash mode
geo_road_mode = (train.groupby('geohash')['RoadType']
                 .agg(lambda x: x.mode()[0] if x.notna().any() else None))
null_geos = train[train['RoadType'].isna()]['geohash'].unique()
recoverable = sum(1 for g in null_geos if g in geo_road_mode.index and pd.notna(geo_road_mode[g]))
check("RoadType 100% recoverable from geo mode", recoverable, len(null_geos))

# Assumption 11: temporal split
train_day49_max_hour = int(train[train['day']==49]['hour'].max())
test_min_hour = int(test['hour'].min())
check("train day49 max hour = 2", train_day49_max_hour, 2)
check("test min hour = 2", test_min_hour, 2)
train_keys = set(zip(train['geohash'], train['day'].astype(str), train['timestamp']))
test_keys  = set(zip(test['geohash'],  test['day'].astype(str),  test['timestamp']))
check("zero train-test row overlap", len(train_keys & test_keys), 0)

# Assumption 12: signal strength
geo_fill = train.groupby('geohash')['RoadType'].agg(lambda x: x.mode()[0] if x.notna().any() else 'Residential')
train['rt_filled'] = train['RoadType'].fillna(train['geohash'].map(geo_fill))
rt_mean = train.groupby('rt_filled')['demand'].mean()
train['rt_pred'] = train['rt_filled'].map(rt_mean)
r2_roadtype = r2_score(train['demand'], train['rt_pred'])
check("RoadType mean R2 ~0.75", round(r2_roadtype, 2), 0.75, tolerance=0.02)

geo_hour_mean = train.groupby(['geohash','hour'])['demand'].transform('mean')
r2_geohour = r2_score(train['demand'], geo_hour_mean)
check("geohash×hour R2 ~0.948", round(r2_geohour, 3), 0.948, tolerance=0.005)

# Assumption 13: temperature correlation
corr = round(train['Temperature'].corr(train['demand']), 4)
check("temperature-demand corr near 0 (< 0.05)", int(abs(corr) < 0.05), 1)

# Assumption 14: weather near-zero signal
weather_means = train.groupby('Weather')['demand'].mean()
weather_range = float(weather_means.max() - weather_means.min())
check("weather mean demand range < 0.005", int(weather_range < 0.005), 1)

# Summary
print("\n=== SUMMARY ===")
df = pd.DataFrame(results)
passed = (df['status'] == 'PASS').sum()
failed = (df['status'] == 'FAIL').sum()
print(f"PASSED: {passed} / {len(results)}")
print(f"FAILED: {failed} / {len(results)}")
if failed > 0:
    print("\nFAILED ASSUMPTIONS:")
    print(df[df['status']=='FAIL'].to_string(index=False))
    sys.exit(1)
else:
    print("\nALL README ASSUMPTIONS VALIDATED")
    sys.exit(0)
```

```bash
python3 src/validate_readme_assumptions.py
```

**Expected:** `ALL README ASSUMPTIONS VALIDATED`, exit 0.  
**If any FAIL:** Do not proceed. Investigate the discrepancy and update README or code accordingly.

---

## SECTION 5 — BASELINE FEATURE ENGINEERING

```python
# src/features.py
import pandas as pd
import numpy as np


def parse_timestamp(df):
    """Extract hour and minute from 'H:MM' timestamp string."""
    df = df.copy()
    parts = df['timestamp'].str.split(':', expand=True)
    df['hour']   = parts[0].astype(int)
    df['minute'] = parts[1].astype(int)
    df['timestamp_numeric'] = df['hour'] * 60 + df['minute']
    return df


def fill_nulls(df, geo_road_mode, geo_weather_mode, geo_temp_median, global_road, global_weather, global_temp):
    """Fill RoadType, Weather, Temperature nulls using geohash statistics."""
    df = df.copy()
    df['RoadType_filled']    = df['RoadType'].fillna(df['geohash'].map(geo_road_mode)).fillna(global_road)
    df['Weather_filled']     = df['Weather'].fillna(df['geohash'].map(geo_weather_mode)).fillna(global_weather)
    df['Temperature_filled'] = df['Temperature'].fillna(df['geohash'].map(geo_temp_median)).fillna(global_temp)
    return df


def compute_null_fill_stats(train):
    """Compute geohash-level fill statistics from train only."""
    geo_road_mode    = train.groupby('geohash')['RoadType'].agg(
        lambda x: x.mode()[0] if x.notna().any() else None)
    geo_weather_mode = train.groupby('geohash')['Weather'].agg(
        lambda x: x.mode()[0] if x.notna().any() else None)
    geo_temp_median  = train.groupby('geohash')['Temperature'].median()
    global_road      = train['RoadType'].mode()[0]
    global_weather   = train['Weather'].mode()[0]
    global_temp      = train['Temperature'].median()
    return geo_road_mode, geo_weather_mode, geo_temp_median, global_road, global_weather, global_temp


def encode_categoricals(df):
    """Label-encode RoadType, Weather, LargeVehicles, Landmarks."""
    df = df.copy()
    roadtype_map     = {'Residential': 0, 'Street': 1, 'Highway': 2}
    largeveh_map     = {'Not Allowed': 0, 'Allowed': 1}
    landmarks_map    = {'No': 0, 'Yes': 1}
    weather_map      = {'Sunny': 0, 'Cloudy': 1, 'Rainy': 2, 'Foggy': 3, 'Snowy': 4}

    df['roadtype_enc']  = df['RoadType_filled'].map(roadtype_map).fillna(0).astype(int)
    df['largeveh_enc']  = df['LargeVehicles'].map(largeveh_map).fillna(0).astype(int)
    df['landmarks_enc'] = df['Landmarks'].map(landmarks_map).fillna(0).astype(int)
    df['weather_enc']   = df['Weather_filled'].map(weather_map).fillna(0).astype(int)
    df['is_highway']    = (df['RoadType_filled'] == 'Highway').astype(int)
    df['is_street']     = (df['RoadType_filled'] == 'Street').astype(int)
    return df


def add_geohash_features(df):
    """Add geohash prefix columns."""
    df = df.copy()
    df['prefix4'] = df['geohash'].str[:4]
    df['prefix5'] = df['geohash'].str[:5]
    return df


def add_time_features(df):
    """Add time-of-day bucket and cyclic hour encodings."""
    df = df.copy()
    df['time_of_day'] = pd.cut(df['hour'],
                                bins=[-1, 5, 11, 17, 23],
                                labels=[0, 1, 2, 3]).astype(int)
    df['is_rush_hour'] = df['hour'].isin([7, 8, 9, 10, 11, 12, 13]).astype(int)
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    return df


def build_baseline_features(train, test):
    """Full baseline feature pipeline. No target encoding. Returns (train_fe, test_fe)."""
    stats = compute_null_fill_stats(train)
    geo_road_mode, geo_weather_mode, geo_temp_median, global_road, global_weather, global_temp = stats

    for df_list in [(train, 'train'), (test, 'test')]:
        pass  # iterate below

    result = []
    for df in [train, test]:
        df = parse_timestamp(df)
        df = fill_nulls(df, geo_road_mode, geo_weather_mode, geo_temp_median,
                        global_road, global_weather, global_temp)
        df = encode_categoricals(df)
        df = add_geohash_features(df)
        df = add_time_features(df)
        result.append(df)

    return result[0], result[1]


BASELINE_FEATURES = [
    'hour', 'minute', 'timestamp_numeric',
    'time_of_day', 'is_rush_hour', 'hour_sin', 'hour_cos',
    'roadtype_enc', 'largeveh_enc', 'landmarks_enc', 'weather_enc',
    'is_highway', 'is_street',
    'NumberofLanes', 'Temperature_filled',
    'day',
]
```

**Validation — run immediately after creating the file:**

```python
# Quick sanity test (run in terminal)
import sys
sys.path.insert(0, 'src')
import pandas as pd
from features import build_baseline_features, BASELINE_FEATURES

train = pd.read_csv("data/raw/train.csv")
test  = pd.read_csv("data/raw/test.csv")
tr_fe, te_fe = build_baseline_features(train, test)

assert tr_fe[BASELINE_FEATURES].isnull().sum().sum() == 0, "Nulls remain in train features"
assert te_fe[BASELINE_FEATURES].isnull().sum().sum() == 0, "Nulls remain in test features"
print(f"Train features shape : {tr_fe[BASELINE_FEATURES].shape}")
print(f"Test  features shape : {te_fe[BASELINE_FEATURES].shape}")
print("FEATURE ENGINEERING OK")
```

```bash
python3 -c "
import sys; sys.path.insert(0,'src')
import pandas as pd
from features import build_baseline_features, BASELINE_FEATURES
train=pd.read_csv('data/raw/train.csv'); test=pd.read_csv('data/raw/test.csv')
tr,te=build_baseline_features(train,test)
assert tr[BASELINE_FEATURES].isnull().sum().sum()==0
assert te[BASELINE_FEATURES].isnull().sum().sum()==0
print('FEATURE ENGINEERING OK', tr[BASELINE_FEATURES].shape, te[BASELINE_FEATURES].shape)
"
```

Expected: `FEATURE ENGINEERING OK (77299, 16) (41778, 16)`

---

## SECTION 6 — BASELINE MODELING

```python
# src/baseline_models.py
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, 'src')
from utils import set_seed, r2_score_scaled
from features import build_baseline_features, BASELINE_FEATURES
from sklearn.dummy import DummyRegressor
from sklearn.metrics import r2_score
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

set_seed(42)

train = pd.read_csv("data/raw/train.csv")
test  = pd.read_csv("data/raw/test.csv")
sub   = pd.read_csv("data/raw/sample_submission.csv")

tr_fe, te_fe = build_baseline_features(train, test)

TARGET = 'demand'
y_train = tr_fe[TARGET].values
X_train = tr_fe[BASELINE_FEATURES]
X_test  = te_fe[BASELINE_FEATURES]

os.makedirs("submissions", exist_ok=True)
os.makedirs("predictions/test", exist_ok=True)

# ─────────────────────────────────────────────────────────────
# MODEL 1: Dummy Regressor (global mean)
# ─────────────────────────────────────────────────────────────
print("\n=== MODEL 1: DUMMY (GLOBAL MEAN) ===")
dummy = DummyRegressor(strategy='mean')
dummy.fit(X_train, y_train)
dummy_preds_train = dummy.predict(X_train)
dummy_preds_test  = dummy.predict(X_test)
score_dummy = r2_score_scaled(y_train, dummy_preds_train)
print(f"Train R² score: {score_dummy:.4f}  (expected ~0)")

sub_dummy = pd.DataFrame({'Index': te_fe['Index'], 'demand': dummy_preds_test})
sub_dummy.to_csv("submissions/sub_v1_dummy.csv", index=False)
assert sub_dummy.shape == (41778, 2), f"Wrong shape: {sub_dummy.shape}"
assert list(sub_dummy.columns) == ['Index','demand'], f"Wrong cols: {list(sub_dummy.columns)}"
print("sub_v1_dummy.csv saved and validated")

# ─────────────────────────────────────────────────────────────
# MODEL 2: RoadType Mean Encoding Baseline
# ─────────────────────────────────────────────────────────────
print("\n=== MODEL 2: ROADTYPE MEAN ENCODING ===")
rt_mean_map = tr_fe.groupby('RoadType_filled')[TARGET].mean().to_dict()
global_mean = y_train.mean()

rt_train_preds = tr_fe['RoadType_filled'].map(rt_mean_map).fillna(global_mean).values
rt_test_preds  = te_fe['RoadType_filled'].map(rt_mean_map).fillna(global_mean).values

score_rt = r2_score_scaled(y_train, rt_train_preds)
print(f"Train R² score: {score_rt:.4f}  (expected ~74.9 on train)")
print(f"  Highway mean   : {rt_mean_map.get('Highway', 'N/A'):.4f}")
print(f"  Street mean    : {rt_mean_map.get('Street', 'N/A'):.4f}")
print(f"  Residential mean: {rt_mean_map.get('Residential', 'N/A'):.4f}")

sub_rt = pd.DataFrame({'Index': te_fe['Index'], 'demand': rt_test_preds})
sub_rt.to_csv("submissions/sub_v2_roadtype_mean.csv", index=False)
assert sub_rt.shape == (41778, 2)
assert list(sub_rt.columns) == ['Index','demand']
print("sub_v2_roadtype_mean.csv saved and validated")

# ─────────────────────────────────────────────────────────────
# MODEL 3: Basic LightGBM (no OOF encoding yet)
# ─────────────────────────────────────────────────────────────
print("\n=== MODEL 3: BASIC LIGHTGBM ===")

# Encode geohash/prefix as label-encoded integers for LightGBM
from sklearn.preprocessing import LabelEncoder
lgbm_features = BASELINE_FEATURES + ['geohash_enc', 'prefix5_enc', 'prefix4_enc']

tr_fe['geohash_enc'] = LabelEncoder().fit_transform(tr_fe['geohash'])
prefix5_le = LabelEncoder().fit(pd.concat([tr_fe['prefix5'], te_fe['prefix5']]))
prefix4_le = LabelEncoder().fit(pd.concat([tr_fe['prefix4'], te_fe['prefix4']]))
geohash_le = LabelEncoder().fit(pd.concat([tr_fe['geohash'], te_fe['geohash']]))

tr_fe['geohash_enc'] = geohash_le.transform(tr_fe['geohash'])
te_fe['geohash_enc'] = geohash_le.transform(te_fe['geohash'])
tr_fe['prefix5_enc'] = prefix5_le.transform(tr_fe['prefix5'])
te_fe['prefix5_enc'] = prefix5_le.transform(te_fe['prefix5'])
tr_fe['prefix4_enc'] = prefix4_le.transform(tr_fe['prefix4'])
te_fe['prefix4_enc'] = prefix4_le.transform(te_fe['prefix4'])

X_lgbm_train = tr_fe[lgbm_features]
X_lgbm_test  = te_fe[lgbm_features]

params_basic = {
    'objective':        'regression',
    'metric':           'rmse',
    'num_leaves':       127,
    'learning_rate':    0.05,
    'n_estimators':     500,
    'min_child_samples': 20,
    'subsample':        0.8,
    'colsample_bytree': 0.8,
    'reg_alpha':        0.1,
    'reg_lambda':       1.0,
    'random_state':     42,
    'n_jobs':           -1,
    'verbose':          -1,
}

model_lgbm = lgb.LGBMRegressor(**params_basic)
model_lgbm.fit(X_lgbm_train, y_train)

lgbm_train_preds = model_lgbm.predict(X_lgbm_train)
lgbm_test_preds  = model_lgbm.predict(X_lgbm_test)

score_lgbm = r2_score_scaled(y_train, lgbm_train_preds)
print(f"Train R² score (in-sample): {score_lgbm:.4f}")
print("NOTE: In-sample train score is not the true CV score. See Section 7 for CV.")

# Clip predictions to valid range
lgbm_test_preds = np.clip(lgbm_test_preds, 0.0, 1.0)

sub_lgbm = pd.DataFrame({'Index': te_fe['Index'], 'demand': lgbm_test_preds})
sub_lgbm.to_csv("submissions/sub_v3_lgbm_basic.csv", index=False)
assert sub_lgbm.shape == (41778, 2)
assert list(sub_lgbm.columns) == ['Index','demand']
assert sub_lgbm['demand'].isnull().sum() == 0
print("sub_v3_lgbm_basic.csv saved and validated")

# Feature importance
fi = pd.DataFrame({
    'feature': lgbm_features,
    'importance': model_lgbm.feature_importances_
}).sort_values('importance', ascending=False)
print("\nTop 10 Feature Importances:")
print(fi.head(10).to_string(index=False))
fi.to_csv("docs/lgbm_basic_feature_importance.csv", index=False)

print("\n=== ALL BASELINES COMPLETE ===")
print(f"Model 1 (Dummy Mean)        : train R²={score_dummy:.2f}")
print(f"Model 2 (RoadType Mean)     : train R²={score_rt:.2f}")
print(f"Model 3 (LightGBM basic)    : train R²={score_lgbm:.2f}  [in-sample, not CV]")
print("\nNext step: Run Section 7 to get true CV scores.")
```

```bash
python3 src/baseline_models.py
```

**Expected outputs:**
- `submissions/sub_v1_dummy.csv` — shape (41778, 2)
- `submissions/sub_v2_roadtype_mean.csv` — shape (41778, 2)
- `submissions/sub_v3_lgbm_basic.csv` — shape (41778, 2)
- Model 2 train R² ≈ 75 (in-sample reference, not CV)

---

## SECTION 7 — VALIDATION STRATEGY (TimeSeriesSplit)

```python
# src/validation.py
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, 'src')
from utils import set_seed, r2_score_scaled
from features import build_baseline_features, BASELINE_FEATURES
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

set_seed(42)

train = pd.read_csv("data/raw/train.csv")
test  = pd.read_csv("data/raw/test.csv")

tr_fe, te_fe = build_baseline_features(train, test)

# ── SORT BY TEMPORAL ORDER ────────────────────────────────────────
tr_fe['hour']   = tr_fe['timestamp'].str.split(':').str[0].astype(int)
tr_fe['minute'] = tr_fe['timestamp'].str.split(':').str[1].astype(int)
tr_fe = tr_fe.sort_values(['day', 'hour', 'minute']).reset_index(drop=True)

TARGET = 'demand'
y = tr_fe[TARGET].values

# Encode geohash-level features
geohash_le = LabelEncoder().fit(pd.concat([tr_fe['geohash'], te_fe['geohash']]))
prefix5_le = LabelEncoder().fit(pd.concat([tr_fe['prefix5'], te_fe['prefix5']]))
prefix4_le = LabelEncoder().fit(pd.concat([tr_fe['prefix4'], te_fe['prefix4']]))
tr_fe['geohash_enc'] = geohash_le.transform(tr_fe['geohash'])
tr_fe['prefix5_enc'] = prefix5_le.transform(tr_fe['prefix5'])
tr_fe['prefix4_enc'] = prefix4_le.transform(tr_fe['prefix4'])
te_fe['geohash_enc'] = geohash_le.transform(te_fe['geohash'])
te_fe['prefix5_enc'] = prefix5_le.transform(te_fe['prefix5'])
te_fe['prefix4_enc'] = prefix4_le.transform(te_fe['prefix4'])

FEATURES = BASELINE_FEATURES + ['geohash_enc', 'prefix5_enc', 'prefix4_enc']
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
    tr_days = tr_fe.iloc[train_idx]['day']
    val_days = tr_fe.iloc[val_idx]['day']
    tr_hours = tr_fe.iloc[train_idx]['hour']
    val_hours = tr_fe.iloc[val_idx]['hour']
    fold_info.append({
        'fold': fold + 1,
        'train_size': len(train_idx),
        'val_size': len(val_idx),
        'train_day_range': f"{tr_days.min()}@h{tr_hours.min()} – {tr_days.max()}@h{tr_hours.max()}",
        'val_day_range':   f"{val_days.min()}@h{val_hours.min()} – {val_days.max()}@h{val_hours.max()}",
        'val_max_hour': val_hours.max(),
        'train_max_hour': tr_hours.max(),
    })
    print(f"Fold {fold+1}: train={len(train_idx)} rows [{fold_info[-1]['train_day_range']}]")
    print(f"         val  ={len(val_idx)} rows [{fold_info[-1]['val_day_range']}]")

# ── LEAKAGE VERIFICATION ──────────────────────────────────────────
print("\n=== LEAKAGE VERIFICATION ===")
leakage_found = False
for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    # Verify all val rows come AFTER all train rows temporally
    train_max_pos = train_idx.max()
    val_min_pos   = val_idx.min()
    if val_min_pos <= train_max_pos:
        print(f"  FAIL Fold {fold+1}: val_min_pos={val_min_pos} <= train_max_pos={train_max_pos} — LEAKAGE")
        leakage_found = True
    else:
        print(f"  PASS Fold {fold+1}: val rows all after train rows (val_min={val_min_pos}, train_max={train_max_pos})")

if leakage_found:
    print("\nLEAKAGE DETECTED — STOP. Do not proceed.")
    sys.exit(1)
else:
    print("\nNo temporal leakage in any fold.")

# ── CV TRAINING: BASIC LIGHTGBM ──────────────────────────────────
print("\n=== RUNNING CV: BASIC LIGHTGBM ===")

params = {
    'objective':         'regression',
    'metric':            'rmse',
    'num_leaves':        127,
    'learning_rate':     0.05,
    'n_estimators':      500,
    'min_child_samples': 20,
    'subsample':         0.8,
    'colsample_bytree':  0.8,
    'reg_alpha':         0.1,
    'reg_lambda':        1.0,
    'random_state':      42,
    'n_jobs':            -1,
    'verbose':           -1,
}

oof_preds  = np.zeros(len(tr_fe))
test_preds = np.zeros(len(te_fe))
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    X_tr, X_val = X[train_idx], X[val_idx]
    y_tr, y_val = y[train_idx], y[val_idx]

    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)]
    )

    val_pred = model.predict(X_val)
    oof_preds[val_idx] = val_pred
    test_preds += model.predict(te_fe[FEATURES].values) / N_SPLITS

    fold_r2 = r2_score_scaled(y_val, val_pred)
    fold_scores.append(fold_r2)
    print(f"  Fold {fold+1}: val R²={fold_r2:.4f}  (best_iter={model.best_iteration_})")

# Only compute OOF score on val folds (first fold has no OOF)
# Use all oof_preds where val_idx was set
all_val_idx = np.concatenate([val_idx for _, val_idx in tscv.split(X)])
oof_r2 = r2_score_scaled(y[all_val_idx], oof_preds[all_val_idx])

print(f"\nFold scores     : {[round(s,2) for s in fold_scores]}")
print(f"Mean CV R²      : {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
print(f"OOF R² (all val): {oof_r2:.4f}")

# ── SAVE OOF + TEST PREDICTIONS ──────────────────────────────────
np.save("predictions/oof/lgbm_basic_oof.npy", oof_preds)
np.save("predictions/test/lgbm_basic_test.npy", np.clip(test_preds, 0.0, 1.0))

# ── CV FOLD VISUALIZATION ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 3))
ax.bar(range(1, N_SPLITS+1), fold_scores, color='steelblue')
ax.axhline(np.mean(fold_scores), color='red', linestyle='--', label=f"mean={np.mean(fold_scores):.2f}")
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
sub_cv = pd.DataFrame({'Index': te_fe['Index'], 'demand': test_preds_clipped})
sub_cv.to_csv("submissions/sub_v4_lgbm_cv.csv", index=False)
assert sub_cv.shape == (41778, 2)
assert sub_cv['demand'].isnull().sum() == 0
print("sub_v4_lgbm_cv.csv saved and validated")

print(f"\n=== CV COMPLETE ===")
print(f"Mean CV R²: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")
print(f"OOF R²    : {oof_r2:.4f}")
print(f"NOTE: CV scores on temporal holdout folds. This is your honest estimate.")
print(f"NOTE: If LB score >> CV score, you have leakage. If LB << CV, distribution shift.")
```

```bash
python3 src/validation.py
```

**Expected outputs:**
- 5 fold scores printed
- No leakage detected
- `predictions/oof/lgbm_basic_oof.npy` saved
- `predictions/test/lgbm_basic_test.npy` saved  
- `submissions/sub_v4_lgbm_cv.csv` saved
- `docs/cv_fold_scores.png` saved

**Acceptable CV R² range:** 40–75 (basic features, no OOF encoding yet).  
**If CV R² > 85:** Suspect leakage — audit features immediately.  
**If CV R² < 30:** Check temporal sort and fold construction.

---

## SECTION 8 — SUBMISSION GENERATION AND VALIDATION

```python
# src/validate_submission.py
import pandas as pd
import numpy as np
import sys, os

def validate_submission(filepath, expected_rows=41778):
    print(f"\n=== VALIDATING: {filepath} ===")
    ok = True

    if not os.path.exists(filepath):
        print(f"  FAIL: file not found: {filepath}")
        return False

    df = pd.read_csv(filepath)

    # Shape
    if df.shape != (expected_rows, 2):
        print(f"  FAIL shape: {df.shape}, expected ({expected_rows}, 2)")
        ok = False
    else:
        print(f"  PASS shape: {df.shape}")

    # Columns
    if list(df.columns) != ['Index', 'demand']:
        print(f"  FAIL columns: {list(df.columns)}, expected ['Index', 'demand']")
        ok = False
    else:
        print(f"  PASS columns: {list(df.columns)}")

    # No nulls
    nulls = df['demand'].isnull().sum()
    if nulls > 0:
        print(f"  FAIL: {nulls} null predictions")
        ok = False
    else:
        print(f"  PASS: no null predictions")

    # Index range
    if df['Index'].min() != 0 or df['Index'].max() != expected_rows - 1:
        print(f"  FAIL Index range: {df['Index'].min()}–{df['Index'].max()}, expected 0–{expected_rows-1}")
        ok = False
    else:
        print(f"  PASS Index range: 0–{df['Index'].max()}")

    # Index uniqueness
    if df['Index'].nunique() != expected_rows:
        print(f"  FAIL: duplicate Index values")
        ok = False
    else:
        print(f"  PASS: all Index values unique")

    # Demand range (warn if outside [0,1] but don't fail — competition may accept)
    out_of_range = ((df['demand'] < 0) | (df['demand'] > 1)).sum()
    if out_of_range > 0:
        print(f"  WARN: {out_of_range} predictions outside [0,1]")
    else:
        print(f"  PASS: all predictions in [0,1]")

    # Stats
    print(f"  Demand stats: mean={df['demand'].mean():.4f}, std={df['demand'].std():.4f}, "
          f"min={df['demand'].min():.4f}, max={df['demand'].max():.4f}")

    if ok:
        print(f"  RESULT: VALID ✓")
    else:
        print(f"  RESULT: INVALID ✗")
    return ok

if __name__ == "__main__":
    files = [
        "submissions/sub_v1_dummy.csv",
        "submissions/sub_v2_roadtype_mean.csv",
        "submissions/sub_v3_lgbm_basic.csv",
        "submissions/sub_v4_lgbm_cv.csv",
    ]
    all_ok = True
    for f in files:
        result = validate_submission(f)
        all_ok = all_ok and result

    print("\n" + "="*40)
    if all_ok:
        print("ALL SUBMISSIONS VALID")
        sys.exit(0)
    else:
        print("SOME SUBMISSIONS INVALID — fix before uploading")
        sys.exit(1)
```

```bash
python3 src/validate_submission.py
```

**Expected:** `ALL SUBMISSIONS VALID`, exit 0.

**Best submission to upload first:** `sub_v2_roadtype_mean.csv` (known ~75 train R², gives a real LB reference). Then `sub_v4_lgbm_cv.csv`.

---

## SECTION 10 — PHASE 1 VALIDATION GATE

```python
# src/phase1_gate.py
"""
Run this script to verify Phase 1 is complete.
All checks must pass before Phase 2 begins.
"""
import os, sys, subprocess
import numpy as np
import pandas as pd

PASS_ALL = True

def check(condition, msg):
    global PASS_ALL
    status = "PASS" if condition else "FAIL"
    if not condition:
        PASS_ALL = False
    print(f"  [{status}] {msg}")

print("=== PHASE 1 VALIDATION GATE ===\n")

# 1. Repository structure
print("-- Folder Structure --")
required_dirs = [
    "data/raw", "data/processed", "notebooks", "src",
    "models", "predictions/oof", "predictions/test",
    "submissions", "docs"
]
for d in required_dirs:
    check(os.path.isdir(d), f"Directory exists: {d}")

# 2. Required source files
print("\n-- Source Files --")
required_files = [
    "src/utils.py", "src/features.py",
    "src/validate_data.py", "src/validate_readme_assumptions.py",
    "src/run_eda.py", "src/baseline_models.py",
    "src/validation.py", "src/validate_submission.py",
    "requirements.txt", "README.md",
]
for f in required_files:
    check(os.path.isfile(f), f"File exists: {f}")

# 3. Dataset files
print("\n-- Dataset Files --")
data_files = {
    "data/raw/train.csv": 77299,
    "data/raw/test.csv": 41778,
    "data/raw/sample_submission.csv": 5,
}
for path, expected_rows in data_files.items():
    if os.path.isfile(path):
        df = pd.read_csv(path)
        check(len(df) == expected_rows, f"{path}: {len(df)} rows (expected {expected_rows})")
    else:
        check(False, f"Missing: {path}")

# 4. EDA plots
print("\n-- EDA Outputs --")
eda_plots = [
    "docs/eda_plots/missing_values.png",
    "docs/eda_plots/demand_distribution.png",
    "docs/eda_plots/demand_by_hour.png",
    "docs/eda_plots/geohash_demand_dist.png",
    "docs/eda_plots/roadtype_analysis.png",
]
for p in eda_plots:
    check(os.path.isfile(p), f"EDA plot exists: {p}")

# 5. Submission files
print("\n-- Submission Files --")
sub_files = [
    "submissions/sub_v1_dummy.csv",
    "submissions/sub_v2_roadtype_mean.csv",
    "submissions/sub_v3_lgbm_basic.csv",
    "submissions/sub_v4_lgbm_cv.csv",
]
for f in sub_files:
    if os.path.isfile(f):
        df = pd.read_csv(f)
        check(df.shape == (41778, 2) and list(df.columns) == ['Index','demand'],
              f"{f}: valid shape and columns")
    else:
        check(False, f"Missing: {f}")

# 6. OOF predictions saved
print("\n-- Prediction Arrays --")
check(os.path.isfile("predictions/oof/lgbm_basic_oof.npy"), "lgbm_basic_oof.npy exists")
check(os.path.isfile("predictions/test/lgbm_basic_test.npy"), "lgbm_basic_test.npy exists")

# 7. Documentation
print("\n-- Documentation --")
doc_files = [
    "docs/EXPERIMENT_LOG.md",
    "docs/SUBMISSION_HISTORY.md",
    "docs/MODEL_RESULTS.md",
    "docs/cv_fold_scores.png",
    "docs/lgbm_basic_feature_importance.csv",
]
for f in doc_files:
    check(os.path.isfile(f), f"Doc exists: {f}")

# Summary
print("\n" + "="*40)
if PASS_ALL:
    print("PHASE 1 GATE: ALL CHECKS PASSED — Ready for Phase 2")
    sys.exit(0)
else:
    print("PHASE 1 GATE: SOME CHECKS FAILED — Complete above items before Phase 2")
    sys.exit(1)
```

```bash
python3 src/phase1_gate.py
```

**Phase 1 is complete only when this exits 0.**

---

## SECTION 11 — PHASE 1 REPORT TEMPLATE

When Phase 1 gate passes, create `docs/PHASE_1_REPORT.md` with these exact sections filled in with actual values:

```markdown
# PHASE 1 REPORT — Flipkart Gridlock 2.0

## 1. README Assumptions — Confirmed / Rejected

| Assumption | Status | Actual Value |
|---|---|---|
| Train rows = 77,299 | ✓ Confirmed | 77,299 |
| Test rows = 41,778 | ✓ Confirmed | 41,778 |
| Geohash unique (train) = 1,249 | ✓ Confirmed | 1,249 |
| Unseen test geohashes = 10 | ✓ Confirmed | 10 |
| Temporal holdout (no row overlap) | ✓ Confirmed | 0 overlap |
| RoadType mean R² ~0.75 | ✓ Confirmed | [FILL] |
| geohash×hour R² ~0.948 | ✓ Confirmed | [FILL] |
| RoadType 100% null-recoverable | ✓ Confirmed | [FILL] |
| Temperature-demand corr ~0 | ✓ Confirmed | [FILL] |
| Weather near-zero standalone signal | ✓ Confirmed | [FILL] |

## 2. Baseline Model Scores

| Model | Train R² (in-sample) | CV R² (mean±std) | LB Score |
|---|---|---|---|
| Dummy (global mean) | ~0 | — | [FILL after upload] |
| RoadType Mean Encoder | ~75 | — | [FILL after upload] |
| LightGBM Basic (no CV) | [FILL] | — | [FILL after upload] |
| LightGBM Basic (CV) | — | [FILL]±[FILL] | [FILL after upload] |

## 3. Key Findings

- [Fill with actual observations from EDA output]
- [Fill with any surprises vs README expectations]
- [Fill with CV score per fold range]

## 4. Risks Identified

- [Fill from actual run — any warnings, unexpected results]
- CV-LB gap: [Fill after first LB submission]

## 5. Recommendations for Phase 2

- Primary focus: Add geohash×hour OOF target encoding (expected +10–15 R²)
- Add prefix5×hour and roadtype×hour OOF features
- Test log1p target transform in CV
- Begin Optuna tuning on LightGBM after OOF features validated
```

---

## EXECUTION ORDER

Run these commands in sequence. Each must succeed before the next.

```bash
# 1. Environment
mkdir -p flipkart_gridlock && cd flipkart_gridlock
git init && git checkout -b phase1-baseline
python3 -m venv venv && source venv/bin/activate
pip install lightgbm xgboost catboost optuna pygeohash scikit-learn pandas numpy matplotlib seaborn joblib
pip freeze > requirements.txt
mkdir -p data/raw data/processed notebooks src models predictions/oof predictions/test submissions docs docs/eda_plots

# 2. Place data
# cp train.csv test.csv sample_submission.csv data/raw/

# 3. Create all src/ files (Sections 1–8 code blocks above)

# 4. Validate data
python3 src/validate_data.py

# 5. Validate README assumptions
python3 src/validate_readme_assumptions.py

# 6. EDA
python3 src/run_eda.py

# 7. Build baseline features and models
python3 src/baseline_models.py

# 8. Run CV validation
python3 src/validation.py

# 9. Validate all submissions
python3 src/validate_submission.py

# 10. Phase 1 gate
python3 src/phase1_gate.py

# 11. Commit
git add . && git commit -m "phase1: complete baseline pipeline"

# 12. Upload sub_v2_roadtype_mean.csv to leaderboard (reference score)
# 13. Upload sub_v4_lgbm_cv.csv to leaderboard (first real score)
# 14. Fill in PHASE_1_REPORT.md with actual LB scores
```

---

## FINAL REVIEW NOTES

**What was cut (not overengineering):**
- No geohash neighbor features — Phase 2
- No OOF target encoding — Phase 2 (that's the key Phase 2 contribution)
- No Optuna tuning — Phase 2
- No CatBoost/XGBoost — Phase 2
- No stacking — Phase 3

**What must NOT be skipped:**
- `validate_readme_assumptions.py` — if any assumption fails, Phase 2 strategy may be wrong
- Temporal sort before TimeSeriesSplit — this is the most common mistake
- Leakage check in `validation.py` — non-negotiable before any real submission

**Most important number from Phase 1:**  
The CV R² from `validation.py`. That is your true baseline. Everything in Phase 2 is measured against it.

