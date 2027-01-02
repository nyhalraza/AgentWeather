"""Ridge vs naive baseline for 24-hour-ahead forecasts.

Reads data/features_preview.csv (made by: python load_backfill.py --dry-run).
Usage:  python ridge_baseline.py
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CSV = "data/features_preview.csv"
VAL_START = pd.Timestamp("2026-05-19 04:00", tz="UTC")  # same period as the EDA baseline
VAL_END = pd.Timestamp("2026-12-23 23:00", tz="UTC")
TARGETS = ["us_aqi", "temperature_c", "humidity_pct", "uv_index", "precip_mm",
           "rain_prob_pct", "wind_speed_kmh", "wind_dir_deg"]

df = pd.read_csv(CSV, parse_dates=["time_utc"]).sort_values("time_utc").reset_index(drop=True)
time = df["time_utc"]

# Inputs: never the target_* columns. wind_dir_sin/cos replace the raw degrees.
features = [c for c in df.select_dtypes("number").columns
            if not c.startswith("target_") and c != "wind_dir_deg"]

# training targets must end before validation starts
is_train = time < VAL_START - pd.Timedelta(hours=24)
is_val = time.between(VAL_START, VAL_END)


def model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=1.0))


for name in TARGETS:
    # rain probability starts late, so only its own model uses it as an input
    cols = [c for c in features if name == "rain_prob_pct" or c != "rain_prob_pct"]
    X = df[cols]
    y = df[f"target_{name}"]
    tr = is_train & y.notna()
    va = is_val & y.notna() & df[name].notna()
    if name == "rain_prob_pct":
        tr = tr & df[name].notna()
    truth, naive = y[va].to_numpy(), df.loc[va, name].to_numpy()

    if name == "wind_dir_deg":  # predict sin and cos, then turn back into degrees
        rad = np.radians(y[tr])
        s = model().fit(X[tr], np.sin(rad)).predict(X[va])
        c = model().fit(X[tr], np.cos(rad)).predict(X[va])
        pred = np.degrees(np.arctan2(s, c)) % 360
    else:
        pred = model().fit(X[tr], y[tr]).predict(X[va])

    for label, p in (("naive", naive), ("ridge", pred)):
        if name == "wind_dir_deg":  # shortest angle; R2 is not meaningful here
            err = (p - truth + 180) % 360 - 180
            rmse, mae, r2 = np.sqrt(np.mean(err**2)), np.mean(np.abs(err)), np.nan
        else:
            rmse = np.sqrt(mean_squared_error(truth, p))
            mae, r2 = mean_absolute_error(truth, p), r2_score(truth, p)
        print(f"{name:16} {label:6} RMSE={rmse:8.2f} MAE={mae:8.2f} R2={r2:6.2f} rows={int(va.sum())}")