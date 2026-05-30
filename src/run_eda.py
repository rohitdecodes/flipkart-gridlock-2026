# src/run_eda.py
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("docs/eda_plots", exist_ok=True)

train = pd.read_csv("data/raw/train.csv")
test = pd.read_csv("data/raw/test.csv")

train["hour"] = train["timestamp"].str.split(":").str[0].astype(int)
train["minute"] = train["timestamp"].str.split(":").str[1].astype(int)
test["hour"] = test["timestamp"].str.split(":").str[0].astype(int)
test["minute"] = test["timestamp"].str.split(":").str[1].astype(int)

# ── 1. DATASET OVERVIEW ──────────────────────────────────────────
print("=== DATASET OVERVIEW ===")
print(f"Train: {train.shape}  |  Test: {test.shape}")
print("\nTrain dtypes:\n", train.dtypes)
print("\nTrain describe:\n", train.describe())

# ── 2. MISSING VALUES ────────────────────────────────────────────
print("\n=== MISSING VALUES ===")
train_null_pct = (train.isnull().sum() / len(train) * 100).round(2)
test_null_pct = (test.isnull().sum() / len(test) * 100).round(2)
null_df = pd.DataFrame({"train_null_%": train_null_pct, "test_null_%": test_null_pct})
print(null_df[null_df.max(axis=1) > 0])

fig, ax = plt.subplots(figsize=(8, 4))
null_df[null_df["train_null_%"] > 0]["train_null_%"].plot(
    kind="bar", ax=ax, color="coral"
)
ax.set_title("Missing Values % (Train)")
ax.set_ylabel("% Missing")
plt.tight_layout()
plt.savefig("docs/eda_plots/missing_values.png", dpi=100)
plt.close()

# ── 3. TARGET DISTRIBUTION ───────────────────────────────────────
print("\n=== DEMAND DISTRIBUTION ===")
print(train["demand"].describe())
print(f"Skewness : {train['demand'].skew():.4f}")
print(f"Kurtosis : {train['demand'].kurtosis():.4f}")
print(f"% < 0.1  : {(train['demand'] < 0.1).mean() * 100:.1f}%")
print(f"% < 0.5  : {(train['demand'] < 0.5).mean() * 100:.1f}%")
print(f"% == 1.0 : {(train['demand'] == 1.0).mean() * 100:.3f}%")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(train["demand"], bins=100, color="steelblue", edgecolor="none")
axes[0].set_title("Demand Distribution (Raw)")
axes[0].set_xlabel("demand")
axes[1].hist(np.log1p(train["demand"]), bins=100, color="steelblue", edgecolor="none")
axes[1].set_title("Demand Distribution (log1p)")
axes[1].set_xlabel("log1p(demand)")
train["demand"].plot(kind="box", ax=axes[2])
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
print(
    f"Train min ts     : day={train.sort_values(['day', 'hour', 'minute']).iloc[0][['day', 'timestamp']].values}"
)
print(
    f"Train max ts     : day={train.sort_values(['day', 'hour', 'minute']).iloc[-1][['day', 'timestamp']].values}"
)
print(
    f"Test  min ts     : day={test.sort_values(['day', 'hour', 'minute']).iloc[0][['day', 'timestamp']].values}"
)

hour_demand = train.groupby("hour")["demand"].mean()
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(hour_demand.index, hour_demand.values, marker="o", color="steelblue")
ax.set_title("Mean Demand by Hour (Train)")
ax.set_xlabel("hour")
ax.set_ylabel("mean demand")
ax.set_xticks(range(24))
ax.axvline(13.5, color="red", linestyle="--", label="test hours end at 13")
ax.legend()
plt.tight_layout()
plt.savefig("docs/eda_plots/demand_by_hour.png", dpi=100)
plt.close()

# ── 5. GEOHASH ANALYSIS ─────────────────────────────────────────
print("\n=== GEOHASH ANALYSIS ===")
print(f"Train unique geohashes : {train['geohash'].nunique()}")
print(f"Test  unique geohashes : {test['geohash'].nunique()}")
unseen = set(test["geohash"].unique()) - set(train["geohash"].unique())
print(f"Unseen in test         : {len(unseen)} -> {unseen}")
print(f"Unique prefix-4        : {train['geohash'].str[:4].unique()}")
print(f"Unique prefix-5 count  : {train['geohash'].str[:5].nunique()}")

geo_demand = train.groupby("geohash")["demand"].mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(geo_demand.values, bins=80, color="teal", edgecolor="none")
ax.set_title("Distribution of Mean Demand per Geohash")
ax.set_xlabel("mean demand")
plt.tight_layout()
plt.savefig("docs/eda_plots/geohash_demand_dist.png", dpi=100)
plt.close()

# Geohash x Hour heatmap (prefix5 for readability)
train["prefix5"] = train["geohash"].str[:5]
pivot = train.groupby(["prefix5", "hour"])["demand"].mean().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(18, 10))
sns.heatmap(pivot, ax=ax, cmap="YlOrRd", linewidths=0)
ax.set_title("Mean Demand by Prefix5 × Hour")
plt.tight_layout()
plt.savefig("docs/eda_plots/prefix5_hour_heatmap.png", dpi=100)
plt.close()

# ── 6. ROADTYPE ANALYSIS ────────────────────────────────────────
print("\n=== ROADTYPE ANALYSIS ===")
print(train["RoadType"].value_counts(dropna=False))
print("\nMean demand by RoadType:")
print(
    train.groupby("RoadType", dropna=False)["demand"]
    .mean()
    .sort_values(ascending=False)
)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
train["RoadType"].value_counts(dropna=False).plot(
    kind="bar", ax=axes[0], color="steelblue"
)
axes[0].set_title("RoadType Value Counts")
train.groupby("RoadType", dropna=False)["demand"].mean().sort_values().plot(
    kind="bar", ax=axes[1], color="coral"
)
axes[1].set_title("Mean Demand by RoadType")
plt.tight_layout()
plt.savefig("docs/eda_plots/roadtype_analysis.png", dpi=100)
plt.close()

# ── 7. WEATHER ANALYSIS ─────────────────────────────────────────
print("\n=== WEATHER ANALYSIS ===")
print(train["Weather"].value_counts(dropna=False))
print("\nMean demand by Weather:")
print(train.groupby("Weather", dropna=False)["demand"].mean())

# ── 8. TEMPERATURE ANALYSIS ─────────────────────────────────────
print("\n=== TEMPERATURE ANALYSIS ===")
print(train["Temperature"].describe())
corr = train["Temperature"].corr(train["demand"])
print(f"Temp-demand Pearson correlation: {corr:.4f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.scatter(
    train["Temperature"].dropna(),
    train.loc[train["Temperature"].notna(), "demand"],
    alpha=0.05,
    s=1,
    color="steelblue",
)
ax.set_title(f"Temperature vs Demand (corr={corr:.4f})")
ax.set_xlabel("Temperature")
ax.set_ylabel("demand")
plt.tight_layout()
plt.savefig("docs/eda_plots/temp_vs_demand.png", dpi=100)
plt.close()

# ── 9. LANES & CATEGORICAL FEATURES ─────────────────────────────
print("\n=== NUMBEROF LANES ===")
print(train["NumberofLanes"].value_counts())
print("\nMean demand by NumberofLanes:")
print(train.groupby("NumberofLanes")["demand"].mean())

print("\n=== LARGEVEHICLES ===")
print(train["LargeVehicles"].value_counts())
print("\nMean demand by LargeVehicles:")
print(train.groupby("LargeVehicles")["demand"].mean())

print("\n=== LANDMARKS ===")
print(train["Landmarks"].value_counts())
print("\nMean demand by Landmarks:")
print(train.groupby("Landmarks")["demand"].mean())

# ── 10. ROADTYPE x HOUR ─────────────────────────────────────────
pivot_rt_hour = train.groupby(["RoadType", "hour"])["demand"].mean().unstack()
print("\n=== ROADTYPE x HOUR ===")
print(pivot_rt_hour.round(3).to_string())

fig, ax = plt.subplots(figsize=(14, 5))
for rt in ["Highway", "Street", "Residential"]:
    if rt in pivot_rt_hour.index:
        ax.plot(pivot_rt_hour.columns, pivot_rt_hour.loc[rt], marker="o", label=rt)
ax.set_title("Mean Demand by RoadType × Hour")
ax.set_xlabel("hour")
ax.set_ylabel("mean demand")
ax.legend()
plt.tight_layout()
plt.savefig("docs/eda_plots/roadtype_x_hour.png", dpi=100)
plt.close()

print("\nEDA COMPLETE. Plots saved to docs/eda_plots/")
