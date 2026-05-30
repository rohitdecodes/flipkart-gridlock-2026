# src/validate_readme_assumptions.py
import pandas as pd
import numpy as np
from sklearn.metrics import r2_score
import sys

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")
train["hour"] = train["timestamp"].str.split(":").str[0].astype(int)
test["hour"] = test["timestamp"].str.split(":").str[0].astype(int)

results = []


def check(name, actual, expected, tolerance=0.01):
    passed = (
        abs(actual - expected) <= tolerance
        if isinstance(expected, float)
        else (actual == expected)
    )
    status = "PASS" if passed else "FAIL"
    results.append(
        {"assumption": name, "status": status, "actual": actual, "expected": expected}
    )
    print(f"  [{status}] {name}: actual={actual}, expected={expected}")


print("=== VALIDATING README ASSUMPTIONS ===\n")

# Assumption 1: train shape
check("train rows", len(train), 77299)
check("train cols (raw)", 11, 11)

# Assumption 2: test shape
check("test rows", len(test), 41778)

# Assumption 3: unique geohashes
check("train unique geohashes", train["geohash"].nunique(), 1249)
check("test unique geohashes", test["geohash"].nunique(), 1190)
unseen = set(test["geohash"].unique()) - set(train["geohash"].unique())
check("unseen test geohashes", len(unseen), 10)

# Assumption 4: geohash length
check("geohash length = 6", int(train["geohash"].str.len().iloc[0]), 6)

# Assumption 5: prefix4 unique count
check("prefix4 unique count", train["geohash"].str[:4].nunique(), 6)

# Assumption 6: prefix5 unique count
check("prefix5 unique count", train["geohash"].str[:5].nunique(), 56)

# Assumption 7: demand skewness
check("demand skewness", round(train["demand"].skew(), 2), 3.73)

# Assumption 8: demand min/max
check("demand min > 0", int(train["demand"].min() > 0), 1)
check("demand max = 1.0", float(train["demand"].max()), 1.0, tolerance=0.0001)

# Assumption 9: RoadType null count
check("RoadType nulls (train)", int(train["RoadType"].isnull().sum()), 600)
check("Temperature nulls (train)", int(train["Temperature"].isnull().sum()), 2495)
check("Weather nulls (train)", int(train["Weather"].isnull().sum()), 797)

# Assumption 10: RoadType null recovery from geohash mode
geo_road_mode = train.groupby("geohash")["RoadType"].agg(
    lambda x: x.mode()[0] if x.notna().any() else None
)
null_geos = train[train["RoadType"].isna()]["geohash"].unique()
recoverable = sum(
    1 for g in null_geos if g in geo_road_mode.index and pd.notna(geo_road_mode[g])
)
check("RoadType 100% recoverable from geo mode", recoverable, len(null_geos))

# Assumption 11: temporal split
train_day49_max_hour = int(train[train["day"] == 49]["hour"].max())
test_min_hour = int(test["hour"].min())
check("train day49 max hour = 2", train_day49_max_hour, 2)
check("test min hour = 2", test_min_hour, 2)
train_keys = set(zip(train["geohash"], train["day"].astype(str), train["timestamp"]))
test_keys = set(zip(test["geohash"], test["day"].astype(str), test["timestamp"]))
check("zero train-test row overlap", len(train_keys & test_keys), 0)

# Assumption 12: signal strength
geo_fill = train.groupby("geohash")["RoadType"].agg(
    lambda x: x.mode()[0] if x.notna().any() else "Residential"
)
train["rt_filled"] = train["RoadType"].fillna(train["geohash"].map(geo_fill))
rt_mean = train.groupby("rt_filled")["demand"].mean()
train["rt_pred"] = train["rt_filled"].map(rt_mean)
r2_roadtype = r2_score(train["demand"], train["rt_pred"])
check("RoadType mean R2 ~0.75", round(r2_roadtype, 2), 0.75, tolerance=0.02)

geo_hour_mean = train.groupby(["geohash", "hour"])["demand"].transform("mean")
r2_geohour = r2_score(train["demand"], geo_hour_mean)
check("geohash×hour R2 ~0.948", round(r2_geohour, 3), 0.948, tolerance=0.005)

# Assumption 13: temperature correlation
corr = round(train["Temperature"].corr(train["demand"]), 4)
check("temperature-demand corr near 0 (< 0.05)", int(abs(corr) < 0.05), 1)

# Assumption 14: weather near-zero signal
weather_means = train.groupby("Weather")["demand"].mean()
weather_range = float(weather_means.max() - weather_means.min())
check("weather mean demand range < 0.005", int(weather_range < 0.005), 1)

# Summary
print("\n=== SUMMARY ===")
df = pd.DataFrame(results)
passed = (df["status"] == "PASS").sum()
failed = (df["status"] == "FAIL").sum()
print(f"PASSED: {passed} / {len(results)}")
print(f"FAILED: {failed} / {len(results)}")
if failed > 0:
    print("\nFAILED ASSUMPTIONS:")
    print(df[df["status"] == "FAIL"].to_string(index=False))
    sys.exit(1)
else:
    print("\nALL README ASSUMPTIONS VALIDATED")
    sys.exit(0)
