"""
predict.py
===========
Loads the trained model and forecasts the next day's household energy
consumption, given the most recent days of history.
"""

import pandas as pd
import numpy as np
import joblib
import argparse
import json


def load_artifacts(model_dir="models"):
    model = joblib.load(f"{model_dir}/forecast_model.pkl")
    feature_cols = joblib.load(f"{model_dir}/feature_cols.pkl")
    model_name = joblib.load(f"{model_dir}/model_name.pkl")
    return model, feature_cols, model_name


def forecast_next_day(recent_history_path="data/features_daily.csv", model_dir="models"):
    """
    Uses the most recent row in the feature dataset (which already has
    lag/rolling features computed) to forecast the next day.
    """
    model, feature_cols, model_name = load_artifacts(model_dir)
    df = pd.read_csv(recent_history_path, parse_dates=["datetime"])
    latest_row = df.iloc[[-1]]

    X = latest_row[feature_cols]
    prediction = model.predict(X)[0]

    return {
        "model_used": model_name,
        "based_on_date": str(latest_row["datetime"].values[0])[:10],
        "predicted_next_day_watt_hours": round(float(prediction), 1),
        "last_known_value_watt_hours": round(float(latest_row["Global_active_power"].values[0]), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/features_daily.csv")
    parser.add_argument("--model_dir", default="models")
    args = parser.parse_args()

    result = forecast_next_day(args.data, args.model_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
