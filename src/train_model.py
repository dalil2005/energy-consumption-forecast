"""
train_model.py
================
Trains a forecasting model for daily household energy consumption.

IMPORTANT time-series methodology notes:
- We NEVER shuffle the data for train/test split. Time-series data must
  be split chronologically (train on the past, test on the future) -
  a random shuffle would leak future information into training and
  produce misleadingly good results.
- We always compare against a naive baseline (persistence model:
  "tomorrow = today"). If our model can't beat this simple baseline,
  it's not adding real value.
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


TARGET = "Global_active_power"

FEATURE_COLS = [
    "day_of_week", "is_weekend", "month_sin", "month_cos",
    f"{TARGET}_lag_1", f"{TARGET}_lag_2", f"{TARGET}_lag_3",
    f"{TARGET}_lag_7", f"{TARGET}_lag_14",
    f"{TARGET}_roll_mean_3", f"{TARGET}_roll_std_3",
    f"{TARGET}_roll_mean_7", f"{TARGET}_roll_std_7",
    f"{TARGET}_roll_mean_14", f"{TARGET}_roll_std_14",
]


def chronological_split(df, test_ratio=0.15):
    split_idx = int(len(df) * (1 - test_ratio))
    train = df.iloc[:split_idx].reset_index(drop=True)
    test = df.iloc[split_idx:].reset_index(drop=True)
    print(f"Train: {train['datetime'].min().date()} to {train['datetime'].max().date()} "
          f"({len(train)} days)")
    print(f"Test:  {test['datetime'].min().date()} to {test['datetime'].max().date()} "
          f"({len(test)} days)")
    return train, test


def evaluate(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"  [{label}] MAE={mae:.2f}  RMSE={rmse:.2f}  R2={r2:.3f}")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def naive_baseline(test_df, target=TARGET):
    """Persistence baseline: predict tomorrow = today (lag_1 feature IS this prediction)."""
    return test_df[f"{target}_lag_1"].values


def train(features_path="data/features_daily.csv", model_dir="models"):
    df = pd.read_csv(features_path, parse_dates=["datetime"])
    train_df, test_df = chronological_split(df)

    X_train, y_train = train_df[FEATURE_COLS], train_df[TARGET]
    X_test, y_test = test_df[FEATURE_COLS], test_df[TARGET]

    print("\n=== Baseline: naive persistence (tomorrow = today) ===")
    baseline_preds = naive_baseline(test_df)
    baseline_metrics = evaluate(y_test, baseline_preds, "Naive baseline")

    print("\n=== Model 1: Linear Regression ===")
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    lr_metrics = evaluate(y_test, lr_preds, "Linear Regression")

    print("\n=== Model 2: Random Forest ===")
    rf = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    rf_metrics = evaluate(y_test, rf_preds, "Random Forest")

    print("\n=== Summary: improvement over naive baseline ===")
    for name, m in [("Linear Regression", lr_metrics), ("Random Forest", rf_metrics)]:
        improvement = (1 - m["mae"] / baseline_metrics["mae"]) * 100
        print(f"  {name}: {improvement:+.1f}% MAE improvement vs baseline")

    # pick the better model by MAE
    best_name, best_model, best_preds = (
        ("random_forest", rf, rf_preds) if rf_metrics["mae"] < lr_metrics["mae"]
        else ("linear_regression", lr, lr_preds)
    )
    print(f"\nBest model: {best_name}")

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(best_model, os.path.join(model_dir, "forecast_model.pkl"))
    joblib.dump(FEATURE_COLS, os.path.join(model_dir, "feature_cols.pkl"))
    joblib.dump(best_name, os.path.join(model_dir, "model_name.pkl"))

    # also save test predictions for the visualization
    results = test_df[["datetime", TARGET]].copy()
    results["naive_baseline"] = baseline_preds
    results["prediction"] = best_preds
    results.to_csv(os.path.join(model_dir, "test_predictions.csv"), index=False)
    print(f"Saved model and test predictions to {model_dir}/")

    return best_model


if __name__ == "__main__":
    train()
