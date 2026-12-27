"""AgentWeather: check what is actually stored in Hopsworks.

Reads raw_observations and weather_features back and prints row counts, time range,
duplicate keys and how many targets are filled in. Expected after the 3-year backfill:
about 26,280 rows in each, no duplicates, 26,256 rows with a target.

    python check_hopsworks.py
Needs HOPSWORKS_API_KEY in .env.
"""

import os
import sys

from dotenv import load_dotenv

import hopsworks

load_dotenv()
api_key = os.getenv("HOPSWORKS_API_KEY")
if not api_key:
    sys.exit("Add HOPSWORKS_API_KEY to your .env file first.")

project = hopsworks.login(api_key_value=api_key)
fs = project.get_feature_store()

for name in ("raw_observations", "weather_features"):
    fg = fs.get_feature_group(name, version=1)
    df = fg.read()
    dupes = int(df.duplicated(subset=["city", "time_utc"]).sum())
    print(f"\n=== {name} ===")
    print(f"rows: {len(df)} | columns: {df.shape[1]} | duplicate keys: {dupes}")
    print(f"time range: {df['time_utc'].min()} -> {df['time_utc'].max()}")
    if name == "weather_features":
        print(f"rows with target_us_aqi: {int(df['target_us_aqi'].notna().sum())}")
        print(f"rows with rain_prob_pct: {int(df['rain_prob_pct'].notna().sum())}")