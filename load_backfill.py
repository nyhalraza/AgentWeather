"""AgentWeather: load the backfill CSV into the Hopsworks Feature Store.

Steps: read data/backfill_hourly.csv -> build features -> write two feature groups:
  raw_observations  (the raw hourly values, as pulled)
  weather_features  (features + 24 h-ahead targets)

Usage (PowerShell):
    python load_backfill.py --dry-run   # builds the features, saves a local preview, no upload
    python load_backfill.py             # uploads to Hopsworks (each write takes ~1-3 minutes)

Needs HOPSWORKS_API_KEY in .env for the upload. Keep features.py in the same folder.
If you change the columns later, use a new feature group version (version=2).
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from features import build_features

CITY = "rawalpindi"
PREVIEW = Path("data/features_preview.csv")


def summarize(feats):
    has_target = feats["target_us_aqi"].notna()
    print(f"Feature table: {len(feats)} rows x {feats.shape[1]} columns")
    print(f"Time range: {feats['time_utc'].min()} -> {feats['time_utc'].max()}")
    print(f"Rows with targets: {int(has_target.sum())} | without (forecast-only): {int((~has_target).sum())}")
    features_only = [c for c in feats.columns if not c.startswith("target_") and c not in ("city", "time_utc")]
    complete = feats[features_only].notna().all(axis=1) & has_target
    print(f"Rows usable for training (all features + target present): {int(complete.sum())}")
    print(f"Rows with any imputed value: {int((feats['imputed_cells'] > 0).sum())}")

    # rain probability can start later than the other columns: show where
    rain = feats["rain_prob_pct"]
    if rain.isna().any():
        first = feats.loc[rain.notna(), "time_utc"].min()
        print(f"Rain probability: {int(rain.isna().sum())} rows missing, first value on {first}")
        features_no_rain = [c for c in features_only if c != "rain_prob_pct"]
        other_targets = [c for c in feats.columns if c.startswith("target_") and c != "target_rain_prob_pct"]
        ok = feats[features_no_rain].notna().all(axis=1) & feats[other_targets].notna().all(axis=1)
        print(f"Rows usable if rain probability is not used as an input or target: {int(ok.sum())}")
    nan_counts = feats[features_only].isna().sum()
    nan_counts = nan_counts[nan_counts > 0].sort_values(ascending=False).head(8)
    if len(nan_counts):
        print("Most NaN feature columns (warm-up rows are expected):")
        print(nan_counts.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/backfill_hourly.csv")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    raw = pd.read_csv(args.csv, index_col=0, parse_dates=True)
    if raw.empty:
        sys.exit(f"{args.csv} is empty.")
    feats = build_features(raw, city=CITY)
    summarize(feats)

    if args.dry_run:
        PREVIEW.parent.mkdir(parents=True, exist_ok=True)
        feats.to_csv(PREVIEW, index=False)
        print(f"\nDry run: nothing uploaded. Preview saved to {PREVIEW}")
        return

    from dotenv import load_dotenv
    import hopsworks

    load_dotenv()
    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        sys.exit("Add HOPSWORKS_API_KEY to your .env file first.")
    project = hopsworks.login(api_key_value=api_key)
    fs = project.get_feature_store()

    raw_df = raw.copy()
    raw_df.index = pd.to_datetime(raw_df.index, utc=True)
    raw_df = raw_df[~raw_df.index.duplicated(keep="first")]
    raw_df.index.name = "time_utc"
    raw_df = raw_df.reset_index()
    raw_df.insert(0, "city", CITY)

    raw_fg = fs.get_or_create_feature_group(
        name="raw_observations", version=1,
        description="Raw hourly weather and air quality for Rawalpindi (Open-Meteo), UTC",
        primary_key=["city", "time_utc"], event_time="time_utc", time_travel_format="HUDI")
    print(f"\nWriting {len(raw_df)} rows to raw_observations ...")
    raw_fg.insert(raw_df, wait=True)

    feat_fg = fs.get_or_create_feature_group(
        name="weather_features", version=1,
        description="Hourly features and 24 h-ahead targets for Rawalpindi",
        primary_key=["city", "time_utc"], event_time="time_utc", time_travel_format="HUDI")
    print(f"\nWriting {len(feats)} rows to weather_features ...")
    feat_fg.insert(feats, wait=True)

    print("\nDone. Check both feature groups in the Hopsworks UI (Feature Store > Feature Groups).")


if __name__ == "__main__":
    main()