"""Daily training: retrain Ridge and keep it only where it beats the registered model.

Reads weather_features from Hopsworks. The newest 60 days with targets are the
validation period; training data ends 24 h before it. The registered model and
the new one are scored on the same rows. Each target is replaced only if the new
model has a lower RMSE. A new registry version is saved if any target improves.

Usage:
    python train_registry.py --dry-run   # train and compare, register nothing
    python train_registry.py
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAME = "agentweather_ridge"
VAL_DAYS = 60
TARGETS = ["us_aqi", "temperature_c", "humidity_pct", "uv_index", "precip_mm",
           "rain_prob_pct", "wind_speed_kmh", "wind_dir_deg"]


def load_features(fs):
    df = fs.get_feature_group("weather_features", version=1).read()
    df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
    df = df.drop_duplicates("time_utc").set_index("time_utc").sort_index()
    return df.select_dtypes("number").astype("float64")


def train(df, name, columns, rows):
    X, y = df.loc[rows, columns], df.loc[rows, f"target_{name}"]
    if name == "wind_dir_deg":  # one model for sin, one for cos
        outputs = [np.sin(np.radians(y)), np.cos(np.radians(y))]
    else:
        outputs = [y]
    models = [make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            Ridge(alpha=1.0)).fit(X, out) for out in outputs]
    return {"models": models, "columns": columns, "train_end": str(X.index.max())}


def rmse(df, name, part, rows):
    outputs = [m.predict(df.loc[rows, part["columns"]]) for m in part["models"]]
    truth = df.loc[rows, f"target_{name}"].to_numpy()
    if name == "wind_dir_deg":
        pred = np.degrees(np.arctan2(*outputs)) % 360
        err = (pred - truth + 180) % 360 - 180
    else:
        err = outputs[0] - truth
    return float(np.sqrt(np.mean(err ** 2)))


def load_champion(mr):
    versions = mr.get_models(MODEL_NAME)
    if not versions:
        return {}
    latest = max(versions, key=lambda m: m.version)
    print(f"Registered model: version {latest.version}")
    return joblib.load(Path(latest.download()) / "bundle.joblib")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        sys.exit("HOPSWORKS_API_KEY is not set.")
    import hopsworks

    project = hopsworks.login(api_key_value=api_key)
    df = load_features(project.get_feature_store())
    mr = project.get_model_registry()
    champion = load_champion(mr)

    val_end = df.index[df["target_us_aqi"].notna()].max()
    val_start = val_end - pd.Timedelta(days=VAL_DAYS)
    print(f"{len(df)} rows. Validation: {val_start} -> {val_end}")
    features = [c for c in df.columns if not c.startswith("target_") and c != "wind_dir_deg"]

    bundle, metrics, improved = {}, {}, []
    for name in TARGETS:
        columns = [c for c in features if name == "rain_prob_pct" or c != "rain_prob_pct"]
        known = df[f"target_{name}"].notna() & df[name].notna()
        train_rows = known & (df.index < val_start - pd.Timedelta(hours=24))
        val_rows = known & (df.index >= val_start) & (df.index <= val_end)

        new = train(df, name, columns, train_rows)
        new_score = rmse(df, name, new, val_rows)
        old = champion.get(name)
        old_score = rmse(df, name, old, val_rows) if old else None

        if old_score is None or new_score < old_score:
            bundle[name], score = new, new_score
            improved.append(name)
        else:
            bundle[name], score = old, old_score
        metrics[f"rmse_{name}"] = round(score, 4)
        before = "none" if old_score is None else f"{old_score:.3f}"
        print(f"{name:16} registered={before:>8}  new={new_score:8.3f}  "
              f"-> {'use new' if name in improved else 'keep registered'}")

    if not improved:
        print("No target improved. Registry unchanged.")
        return
    if args.dry_run:
        print("Dry run: nothing registered.")
        return
    with tempfile.TemporaryDirectory() as folder:
        joblib.dump(bundle, Path(folder) / "bundle.joblib")
        model = mr.python.create_model(
            name=MODEL_NAME, metrics=metrics,
            description=f"Ridge, 24 h ahead. Updated: {', '.join(improved)}")
        model.save(folder)
    print(f"Registered {MODEL_NAME} version {model.version}")


if __name__ == "__main__":
    main()