# src/features.py
import pandas as pd
import numpy as np


def parse_timestamp(df):
    """Extract hour and minute from 'H:MM' timestamp string."""
    df = df.copy()
    parts = df["timestamp"].str.split(":", expand=True)
    df["hour"] = parts[0].astype(int)
    df["minute"] = parts[1].astype(int)
    df["timestamp_numeric"] = df["hour"] * 60 + df["minute"]
    return df


def fill_nulls(
    df,
    geo_road_mode,
    geo_weather_mode,
    geo_temp_median,
    global_road,
    global_weather,
    global_temp,
):
    """Fill RoadType, Weather, Temperature nulls using geohash statistics."""
    df = df.copy()
    df["RoadType_filled"] = (
        df["RoadType"].fillna(df["geohash"].map(geo_road_mode)).fillna(global_road)
    )
    df["Weather_filled"] = (
        df["Weather"].fillna(df["geohash"].map(geo_weather_mode)).fillna(global_weather)
    )
    df["Temperature_filled"] = (
        df["Temperature"].fillna(df["geohash"].map(geo_temp_median)).fillna(global_temp)
    )
    return df


def compute_null_fill_stats(train):
    """Compute geohash-level fill statistics from train only."""
    geo_road_mode = train.groupby("geohash")["RoadType"].agg(
        lambda x: x.mode()[0] if x.notna().any() else None
    )
    geo_weather_mode = train.groupby("geohash")["Weather"].agg(
        lambda x: x.mode()[0] if x.notna().any() else None
    )
    geo_temp_median = train.groupby("geohash")["Temperature"].median()
    global_road = train["RoadType"].mode()[0]
    global_weather = train["Weather"].mode()[0]
    global_temp = train["Temperature"].median()
    return (
        geo_road_mode,
        geo_weather_mode,
        geo_temp_median,
        global_road,
        global_weather,
        global_temp,
    )


def encode_categoricals(df):
    """Label-encode RoadType, Weather, LargeVehicles, Landmarks."""
    df = df.copy()
    roadtype_map = {"Residential": 0, "Street": 1, "Highway": 2}
    largeveh_map = {"Not Allowed": 0, "Allowed": 1}
    landmarks_map = {"No": 0, "Yes": 1}
    weather_map = {"Sunny": 0, "Cloudy": 1, "Rainy": 2, "Foggy": 3, "Snowy": 4}

    df["roadtype_enc"] = df["RoadType_filled"].map(roadtype_map).fillna(0).astype(int)
    df["largeveh_enc"] = df["LargeVehicles"].map(largeveh_map).fillna(0).astype(int)
    df["landmarks_enc"] = df["Landmarks"].map(landmarks_map).fillna(0).astype(int)
    df["weather_enc"] = df["Weather_filled"].map(weather_map).fillna(0).astype(int)
    df["is_highway"] = (df["RoadType_filled"] == "Highway").astype(int)
    df["is_street"] = (df["RoadType_filled"] == "Street").astype(int)
    return df


def add_geohash_features(df):
    """Add geohash prefix columns."""
    df = df.copy()
    df["prefix4"] = df["geohash"].str[:4]
    df["prefix5"] = df["geohash"].str[:5]
    return df


def add_time_features(df):
    """Add time-of-day bucket and cyclic hour encodings."""
    df = df.copy()
    df["time_of_day"] = pd.cut(
        df["hour"], bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3]
    ).astype(int)
    df["is_rush_hour"] = df["hour"].isin([7, 8, 9, 10, 11, 12, 13]).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    return df


def build_baseline_features(train, test):
    """Full baseline feature pipeline. No target encoding. Returns (train_fe, test_fe)."""
    stats = compute_null_fill_stats(train)
    (
        geo_road_mode,
        geo_weather_mode,
        geo_temp_median,
        global_road,
        global_weather,
        global_temp,
    ) = stats

    for df_list in [(train, "train"), (test, "test")]:
        pass  # iterate below

    result = []
    for df in [train, test]:
        df = parse_timestamp(df)
        df = fill_nulls(
            df,
            geo_road_mode,
            geo_weather_mode,
            geo_temp_median,
            global_road,
            global_weather,
            global_temp,
        )
        df = encode_categoricals(df)
        df = add_geohash_features(df)
        df = add_time_features(df)
        result.append(df)

    return result[0], result[1]


BASELINE_FEATURES = [
    "hour",
    "minute",
    "timestamp_numeric",
    "time_of_day",
    "is_rush_hour",
    "hour_sin",
    "hour_cos",
    "roadtype_enc",
    "largeveh_enc",
    "landmarks_enc",
    "weather_enc",
    "is_highway",
    "is_street",
    "NumberofLanes",
    "Temperature_filled",
    "day",
]
