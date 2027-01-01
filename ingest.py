"""AgentWeather: hourly ingestion.

Fetches the last few days from Open-Meteo, builds features and upserts them into
raw_observations and weather_features. Re-running is safe (key: city + time_utc),
and each run also fills gaps and targets inside its window.
OpenWeather and AQICN are live cross-checks only: printed, never stored.

Usage:
    python ingest.py --dry-run     # fetch and build, no upload
    python ingest.py               # upload the last 10 days
    python ingest.py --days 3
"""

import argparse
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
from dotenv import load_dotenv

from backfill import (LAT, LON, OM_AIR, OM_HIST, OM_WEATHER_VARS, OW_KEY, RANGES,
                      get_json, om_frame)
from features import build_features

CITY = "rawalpindi"
WARMUP_DAYS = 2  # fetched for lags and rolling means, not uploaded
AQICN_STATION = "A576574"


def fetch(url, variables, start, end):
    params = {"latitude": LAT, "longitude": LON, "timezone": "UTC",
              "hourly": ",".join(variables),
              "start_date": start.isoformat(), "end_date": end.isoformat()}
    data, err = get_json(url, params)
    if data is None:
        sys.exit(f"Open-Meteo failed ({err}). Nothing uploaded; the next run will catch up.")
    return om_frame(data)


def cross_check():
    """Best effort: a failure here never stops the run."""
    key = os.getenv("OPENWEATHER_API_KEY") or OW_KEY
    token = os.getenv("AQICN_TOKEN")
    station = os.getenv("AQICN_STATION") or AQICN_STATION
    checks = []
    if key:
        checks.append(("OpenWeather PM2.5 (ug/m3)",
                       "https://api.openweathermap.org/data/2.5/air_pollution",
                       {"lat": LAT, "lon": LON, "appid": key},
                       lambda d: d["list"][0]["components"]["pm2_5"]))
    if token:
        checks.append(("AQICN PM2.5 (AQI index)",
                       f"https://api.waqi.info/feed/{station}/",
                       {"token": token},
                       lambda d: d["data"]["iaqi"]["pm25"]["v"]))
    for label, url, params, pick in checks:
        data, err = get_json(url, params, timeout=20)
        try:
            print(f"Cross-check {label}: {pick(data)}" if data else f"Cross-check {label} skipped: {err}")
        except (KeyError, IndexError, TypeError):
            print(f"Cross-check {label} skipped: unexpected response")


def match_schema(df, fg):
    """Cast columns to the types already stored in the feature group."""
    types = {"bigint": "Int64", "int": "Int32", "double": "float64", "float": "float32"}
    out = pd.DataFrame(index=df.index)
    for f in fg.features:
        col = df[f.name] if f.name in df else pd.Series(float("nan"), index=df.index)
        kind = types.get(f.type)
        if kind:
            col = col.round().astype(kind) if kind.startswith("Int") else col.astype(kind)
        out[f.name] = col
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    load_dotenv()

    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    first_upload = now - timedelta(days=args.days)
    start = (first_upload - timedelta(days=WARMUP_DAYS)).date()

    weather = fetch(OM_HIST, OM_WEATHER_VARS + ["precipitation_probability"], start, now.date())
    air = fetch(OM_AIR, ["pm2_5", "pm10", "us_aqi"], start, now.date())
    raw = pd.concat([weather, air], axis=1)
    raw = raw[raw.index <= now]  # the API also returns future hours: never store them
    for col, (lo, hi) in RANGES.items():
        if col in raw:
            raw[col] = raw[col].where(raw[col].between(lo, hi))

    feats = build_features(raw, city=CITY)
    cutoff = pd.Timestamp(first_upload, tz="UTC")
    feats = feats[feats["time_utc"] >= cutoff]

    raw_df = raw.copy()
    raw_df.index = pd.to_datetime(raw_df.index, utc=True)
    raw_df.index.name = "time_utc"
    raw_df = raw_df[raw_df.index >= cutoff].reset_index()
    raw_df.insert(0, "city", CITY)

    print(f"Built {len(feats)} rows: {feats['time_utc'].min()} -> {feats['time_utc'].max()}")
    latest_missing = [c for c, v in raw_df.iloc[-1].items() if pd.isna(v)]
    print(f"Missing in latest row: {latest_missing or 'nothing'}")
    cross_check()

    if args.dry_run:
        print("Dry run: nothing uploaded.")
        return

    api_key = os.getenv("HOPSWORKS_API_KEY")
    if not api_key:
        sys.exit("HOPSWORKS_API_KEY is not set.")
    import hopsworks

    fs = hopsworks.login(api_key_value=api_key).get_feature_store()
    for name, df in (("raw_observations", raw_df), ("weather_features", feats)):
        fg = fs.get_feature_group(name, version=1)
        print(f"Writing {len(df)} rows to {name} ...")
        fg.insert(match_schema(df, fg), wait=False)
    print("Done.")


if __name__ == "__main__":
    main()
