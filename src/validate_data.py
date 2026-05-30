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
test = pd.read_csv("data/raw/test.csv")
sub = pd.read_csv("data/raw/sample_submission.csv")

print("=== SHAPE CHECKS ===")
check(
    train.shape == (77299, 11),
    f"train shape OK: {train.shape}",
    f"train shape WRONG: {train.shape}",
)
check(
    test.shape == (41778, 10),
    f"test shape OK: {test.shape}",
    f"test shape WRONG: {test.shape}",
)
check(
    sub.shape[1] == 2, f"sub has 2 cols OK", f"sub cols WRONG: {sub.columns.tolist()}"
)

print("\n=== COLUMN CHECKS ===")
required_train = {
    "Index",
    "geohash",
    "day",
    "timestamp",
    "demand",
    "RoadType",
    "NumberofLanes",
    "LargeVehicles",
    "Landmarks",
    "Temperature",
    "Weather",
}
required_test = required_train - {"demand"}
check(
    required_train == set(train.columns),
    "train columns OK",
    f"train cols WRONG: {set(train.columns)}",
)
check(
    required_test == set(test.columns),
    "test columns OK",
    f"test cols WRONG: {set(test.columns)}",
)
check(
    list(sub.columns) == ["Index", "demand"],
    "sub columns OK",
    f"sub cols WRONG: {list(sub.columns)}",
)

print("\n=== TARGET CHECKS ===")
check("demand" in train.columns, "demand in train", "demand missing from train")
check(
    "demand" not in test.columns, "demand absent from test", "LEAKAGE: demand in test"
)
check(
    train["demand"].isnull().sum() == 0,
    "no nulls in demand",
    f"nulls in demand: {train['demand'].isnull().sum()}",
)
check(train["demand"].min() >= 0, "demand >= 0", f"demand min: {train['demand'].min()}")
check(
    train["demand"].max() <= 1.0,
    "demand <= 1.0",
    f"demand max: {train['demand'].max()}",
)

print("\n=== NULL CHECKS ===")
train_nulls = train.isnull().sum()
test_nulls = test.isnull().sum()
print(f"  Train nulls:\n{train_nulls[train_nulls > 0].to_string()}")
print(f"  Test nulls:\n{test_nulls[test_nulls > 0].to_string()}")
check(
    train_nulls["RoadType"] == 600,
    "RoadType nulls=600",
    f"RoadType nulls={train_nulls['RoadType']}",
)
check(
    train_nulls["Temperature"] == 2495,
    "Temperature nulls=2495",
    f"Temperature nulls={train_nulls['Temperature']}",
)
check(
    train_nulls["Weather"] == 797,
    "Weather nulls=797",
    f"Weather nulls={train_nulls['Weather']}",
)

print("\n=== DUPLICATE CHECKS ===")
train_dups = train.duplicated().sum()
test_dups = test.duplicated().sum()
check(
    train_dups == 0,
    "no duplicate rows in train",
    f"{train_dups} duplicate rows in train",
)
check(
    test_dups == 0, "no duplicate rows in test", f"{test_dups} duplicate rows in test"
)

print("\n=== INDEX CHECKS ===")
check(
    test["Index"].min() == 0,
    "test Index starts at 0",
    f"test Index min={test['Index'].min()}",
)
check(
    test["Index"].max() == 41777,
    "test Index ends at 41777",
    f"test Index max={test['Index'].max()}",
)
check(
    test["Index"].nunique() == 41778,
    "test Index all unique",
    f"test Index duplicates exist",
)

print("\n=== TEMPORAL STRUCTURE ===")
train["hour"] = train["timestamp"].str.split(":").str[0].astype(int)
test["hour"] = test["timestamp"].str.split(":").str[0].astype(int)
check(
    sorted(train["day"].unique()) == [48, 49],
    "train days=[48,49]",
    f"train days={sorted(train['day'].unique())}",
)
check(
    sorted(test["day"].unique()) == [49],
    "test day=[49]",
    f"test days={sorted(test['day'].unique())}",
)

train_max_hour_day49 = train[train["day"] == 49]["hour"].max()
test_min_hour = test["hour"].min()
check(
    train_max_hour_day49 < test_min_hour or train_max_hour_day49 == 2,
    f"temporal split OK (train day49 max_hour={train_max_hour_day49}, test min_hour={test_min_hour})",
    f"temporal split UNCLEAR: train day49 max_hour={train_max_hour_day49}, test min_hour={test_min_hour}",
)

print("\n=== GEOHASH CHECKS ===")
train_geos = set(train["geohash"].unique())
test_geos = set(test["geohash"].unique())
unseen = test_geos - train_geos
check(
    train["geohash"].str.len().nunique() == 1,
    "all geohashes same length",
    "mixed geohash lengths",
)
check(
    train["geohash"].str.len().iloc[0] == 6,
    "geohash length=6",
    f"geohash length={train['geohash'].str.len().iloc[0]}",
)
check(
    len(unseen) == 10,
    f"unseen geohashes=10",
    f"unseen geohashes={len(unseen)}: {unseen}",
)

print("\n=== TRAIN-TEST LEAKAGE CHECK ===")
train_keys = set(zip(train["geohash"], train["day"].astype(str), train["timestamp"]))
test_keys = set(zip(test["geohash"], test["day"].astype(str), test["timestamp"]))
overlap = train_keys & test_keys
check(
    len(overlap) == 0,
    "zero row overlap between train and test",
    f"LEAKAGE: {len(overlap)} overlapping (geo,day,ts) keys",
)

print("\n" + ("=" * 40))
if PASS:
    print("ALL CHECKS PASSED")
    sys.exit(0)
else:
    print("SOME CHECKS FAILED — review above")
    sys.exit(1)
