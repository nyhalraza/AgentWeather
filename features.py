"""AgentWeather feature engineering.

One function, build_features(), used by BOTH the historical backfill and the
hourly pipeline, so training data and live data are built the same way.

Input : hourly table indexed by UTC time with the raw Open-Meteo columns
        (om_temperature_2m, om_relative_humidity_2m, om_precipitation,
         om_precipitation_probability, om_wind_speed_10m, om_wind_direction_10m,
         om_uv_index, om_pm2_5, om_pm10, om_us_aqi).
Output: one row per hour with current values, time features, rate of change,
        24 h lags, rolling stats and the targets (value 24 h ahead).

Rules (for your report)
- Imputation: gaps of up to MAX_GAP_HOURS hours are filled by linear interpolation.
  Longer gaps stay NaN (those rows are dropped at training time).
  `imputed_cells` counts the values filled in each row.
- No leakage: every feature uses only the current hour and earlier hours.
  Each target_* column is the value 24 hours later.
- The newest 24 rows have no target (NaN): they are for forecasting only.
- The first 24 rows have NaN lag/rolling features (warm-up): drop them for training.
- Naive baseline for a 24 h forecast = the current value of the metric.
- Wind direction is circular, so sin/cos versions are added. Interpolation of wind
  direction is linear on the degrees (fine for gaps of 3 h or less).
"""

import numpy as np
import pandas as pd

MAX_GAP_HOURS = 3
HORIZON_HOURS = 24

RAW_TO_FEATURE = {
    "om_temperature_2m": "temperature_c",
    "om_relative_humidity_2m": "humidity_pct",
    "om_precipitation": "precip_mm",
    "om_precipitation_probability": "rain_prob_pct",
    "om_wind_speed_10m": "wind_speed_kmh",
    "om_wind_direction_10m": "wind_dir_deg",
    "om_uv_index": "uv_index",
    "om_pm2_5": "pm2_5",
    "om_pm10": "pm10",
    "om_us_aqi": "us_aqi",
}
BASE_COLS = list(RAW_TO_FEATURE.values())
TARGET_BASE = ["us_aqi", "temperature_c", "precip_mm", "rain_prob_pct",
               "humidity_pct", "uv_index", "wind_speed_kmh", "wind_dir_deg"]
CHANGE_COLS = ["temperature_c", "humidity_pct", "wind_speed_kmh", "pm2_5", "us_aqi"]
ROLL_COLS = ["temperature_c", "humidity_pct", "wind_speed_kmh", "pm2_5", "us_aqi"]
LAG_COLS = ["temperature_c", "humidity_pct", "wind_speed_kmh", "pm2_5", "us_aqi",
            "uv_index", "precip_mm"]


def fill_short_gaps(s, max_gap):
    """Linearly interpolate NaN runs of at most max_gap values; leave longer runs NaN."""
    isna = s.isna()
    run_id = (isna != isna.shift()).cumsum()
    run_len = isna.groupby(run_id).transform("sum")
    filled = s.interpolate(method="linear", limit_area="inside")
    return filled.where(~(isna & (run_len > max_gap)), np.nan)


def to_hourly(df, max_gap=MAX_GAP_HOURS):
    """UTC index, one row per hour, duplicates removed, short gaps imputed."""
    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    full = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC")
    df = df.reindex(full)
    missing = df.isna()
    df = df.apply(lambda col: fill_short_gaps(col, max_gap))
    df["imputed_cells"] = (missing & df.notna()).sum(axis=1).astype("int64")
    return df


def build_features(raw, city="rawalpindi"):
    absent = [c for c in RAW_TO_FEATURE if c not in raw.columns]
    if absent:
        raise KeyError(f"raw table is missing columns: {absent}")
    hourly = to_hourly(raw[list(RAW_TO_FEATURE)].rename(columns=RAW_TO_FEATURE))

    out = hourly[BASE_COLS].astype("float64").copy()
    idx = out.index

    # time features
    out["hour_of_day"] = idx.hour
    out["day_of_week"] = idx.dayofweek
    out["day_of_month"] = idx.day
    out["month_of_year"] = idx.month
    out["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    out["month_sin"] = np.sin(2 * np.pi * (idx.month - 1) / 12)
    out["month_cos"] = np.cos(2 * np.pi * (idx.month - 1) / 12)
    out["wind_dir_sin"] = np.sin(np.deg2rad(out["wind_dir_deg"]))
    out["wind_dir_cos"] = np.cos(np.deg2rad(out["wind_dir_deg"]))

    # rate of change (current minus earlier value)
    for c in CHANGE_COLS:
        out[f"{c}_diff_1h"] = out[c].diff(1)
        out[f"{c}_diff_3h"] = out[c].diff(3)

    # rolling means over the past 6 h and 24 h (current hour included, full window only)
    for c in ROLL_COLS:
        out[f"{c}_mean_6h"] = out[c].rolling(6, min_periods=6).mean()
        out[f"{c}_mean_24h"] = out[c].rolling(24, min_periods=24).mean()
    out["precip_sum_6h"] = out["precip_mm"].rolling(6, min_periods=6).sum()
    out["precip_sum_24h"] = out["precip_mm"].rolling(24, min_periods=24).sum()

    # value 24 hours ago
    for c in LAG_COLS:
        out[f"{c}_lag_24h"] = out[c].shift(24)

    out["imputed_cells"] = hourly["imputed_cells"]

    # targets: the value 24 hours ahead
    for c in TARGET_BASE:
        out[f"target_{c}"] = out[c].shift(-HORIZON_HOURS)

    out.index.name = "time_utc"
    out = out.reset_index()
    out.insert(0, "city", city)
    return out