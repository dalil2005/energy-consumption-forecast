"""
prepare_data.py
=================
Loads the raw daily household power consumption data (real data,
UCI Individual Household Electric Power Consumption dataset,
aggregated to daily resolution), cleans it, and engineers time-series
features needed for forecasting.

Source of raw data:
UCI Machine Learning Repository - Individual household electric power
consumption Data Set. Measurements from a house in Sceaux, France,
Dec 2006 - Nov 2010. Original citation:
Georges Hebrail & Alice Berard, EDF R&D, France.
"""

import pandas as pd
import numpy as np
import os


def load_raw_data(path="data/raw_daily_power_consumption.csv"):
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def add_calendar_features(df):
    df["day_of_week"] = df["datetime"].dt.dayofweek  # 0=Monday
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["datetime"].dt.month
    df["day_of_year"] = df["datetime"].dt.dayofyear
    # cyclical encoding so the model understands Dec 31 -> Jan 1 is a small step
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df


def add_lag_features(df, target_col="Global_active_power", lags=(1, 2, 3, 7, 14)):
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df


def add_rolling_features(df, target_col="Global_active_power", windows=(3, 7, 14)):
    for w in windows:
        df[f"{target_col}_roll_mean_{w}"] = (
            df[target_col].shift(1).rolling(window=w).mean()
        )
        df[f"{target_col}_roll_std_{w}"] = (
            df[target_col].shift(1).rolling(window=w).std()
        )
    return df


def build_feature_dataset(raw_path="data/raw_daily_power_consumption.csv",
                            out_path="data/features_daily.csv"):
    df = load_raw_data(raw_path)
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)

    # Rows at the start won't have enough history for the longest lag/window - drop them
    before = len(df)
    df = df.dropna().reset_index(drop=True)
    after = len(df)
    print(f"Dropped {before - after} rows lacking full lag/rolling history "
          f"(need {max(14, 14)} days of prior history).")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved feature dataset: {out_path} ({len(df)} rows, {len(df.columns)} columns)")
    return df


if __name__ == "__main__":
    build_feature_dataset()
