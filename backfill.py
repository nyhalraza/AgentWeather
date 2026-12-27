"""AgentWeather: historical backfill for Rawalpindi.

Pulls hourly history and writes ONE table (UTC): data/backfill_hourly.csv
  om_*  Open-Meteo Historical Forecast API -> weather, UV, rain probability
  om_*  Open-Meteo Air Quality API         -> pm2_5, pm10, us_aqi (CAMS model)
  ow_*  OpenWeather Air Pollution history  -> pollutants + AQI on a 1-5 scale

Raw responses are cached in data/raw/backfill/, so a re-run only fetches chunks
that are missing or failed. A JSON report is written to data/backfill_report.json.

Usage (PowerShell):
    $env:OPENWEATHER_API_KEY="..."
    python backfill.py              # last 365 days, ending 3 days ago
    python backfill.py --days 180
    python backfill.py --ow-chunk-days 3   # smaller OpenWeather windows
    python backfill.py --days 1095 --skip-ow   # 3 years from Open-Meteo only

Units: temperature C, wind km/h, precipitation mm, humidity %, pollutants ug/m3.
Attribution to keep in your README/report: Open-Meteo, CAMS (air quality), OpenWeather.
"""

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

LAT, LON = 33.5651, 73.0169
OW_KEY = os.getenv("OPENWEATHER_API_KEY")
HEADERS = {"User-Agent": "agentweather-student-project/0.1"}

CACHE = Path("data/raw/backfill")
OUT_CSV = Path("data/backfill_hourly.csv")
OUT_REPORT = Path("data/backfill_report.json")
END_LAG_DAYS = 3  # recent days are not final in the history APIs

OM_HIST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OM_AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
OW_AIR = "https://api.openweathermap.org/data/2.5/air_pollution/history"
OM_WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                   "wind_speed_10m", "wind_direction_10m", "uv_index"]

# Values outside these ranges are set to NaN (and counted in the report).
RANGES = {
    "om_temperature_2m": (-50, 60), "om_relative_humidity_2m": (0, 100),
    "om_precipitation": (0, 200), "om_precipitation_probability": (0, 100),
    "om_wind_speed_10m": (0, 250), "om_wind_direction_10m": (0, 360),
    "om_uv_index": (0, 20), "om_pm2_5": (0, 1000), "om_pm10": (0, 2000),
    "om_us_aqi": (0, 500), "ow_aqi": (1, 5),
}


def get_json(url, params, timeout=60):
    """One retry only for timeouts and 5xx. Returns (data, error). Never raises."""
    for attempt in (1, 2):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
        except requests.Timeout:
            if attempt == 2:
                return None, "timeout"
            time.sleep(2)
            continue
        except requests.RequestException as exc:
            return None, f"request error: {type(exc).__name__}"
        if r.status_code >= 500 and attempt == 1:
            time.sleep(2)
            continue
        if r.status_code != 200:
            reason = ""
            try:
                reason = r.json().get("reason", "")
            except ValueError:
                pass
            return None, f"HTTP {r.status_code} {reason}".strip()
        try:
            return r.json(), None
        except ValueError:
            return None, "invalid JSON"
    return None, "failed"


def date_chunks(start, end, size):
    s = start
    while s <= end:
        e = min(s + timedelta(days=size - 1), end)
        yield s, e
        s = e + timedelta(days=1)


def fetch_chunk(key, url, params):
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), None
    data, err = get_json(url, params)
    if data is not None:
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        time.sleep(0.5)  # be polite
    return data, err


def om_frame(data):
    df = pd.DataFrame(data["hourly"])
    df["time_utc"] = pd.to_datetime(df.pop("time"))
    return df.set_index("time_utc").add_prefix("om_")


def ow_frame(data):
    rows = []
    for item in data.get("list", []):
        row = {"time_utc": datetime.fromtimestamp(item["dt"], tz=timezone.utc).replace(tzinfo=None),
               "ow_aqi": item["main"]["aqi"]}
        row.update({f"ow_{k}": v for k, v in item["components"].items()})
        rows.append(row)
    if not rows:
        raise ValueError("no rows")
    return pd.DataFrame(rows).set_index("time_utc")


def collect(label, chunks, make_request, to_frame, failures):
    frames = []
    for s, e in chunks:
        url, params, key = make_request(s, e)
        data, err = fetch_chunk(key, url, params)
        if data is not None:
            try:
                frames.append(to_frame(data))
                print(f"[OK  ] {label} {s}..{e}")
                continue
            except (KeyError, ValueError, TypeError) as exc:
                err = f"unexpected response: {exc}"
        failures.append({"source": label, "chunk": f"{s}..{e}", "error": err})
        print(f"[FAIL] {label} {s}..{e}: {err}")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="first")]


def unix_midnight(d):
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--ow-chunk-days", type=int, default=30,
                    help="window size per OpenWeather history call (try 1-7 if you get 504s)")
    ap.add_argument("--skip-ow", action="store_true",
                    help="skip OpenWeather history (its endpoint was unreliable); no API key needed")
    args = ap.parse_args()
    if not OW_KEY and not args.skip_ow:
        sys.exit("Set OPENWEATHER_API_KEY first (or use --skip-ow).")

    end = date.today() - timedelta(days=END_LAG_DAYS)
    start = end - timedelta(days=args.days - 1)
    print(f"Backfill {start} -> {end} ({args.days} days), UTC hourly\n")
    failures = []
    base = {"latitude": LAT, "longitude": LON, "timezone": "UTC"}

    def om_request(variables, url, tag):
        def make(s, e):
            params = {**base, "hourly": ",".join(variables),
                      "start_date": s.isoformat(), "end_date": e.isoformat()}
            return url, params, f"{tag}_{s}_{e}"
        return make

    def ow_request(s, e):
        params = {"lat": LAT, "lon": LON, "appid": OW_KEY,
                  "start": unix_midnight(s), "end": unix_midnight(e + timedelta(days=1))}
        return OW_AIR, params, f"ow_air_{s}_{e}"

    om_w = collect("om_weather", date_chunks(start, end, 60),
                   om_request(OM_WEATHER_VARS, OM_HIST, "om_weather"), om_frame, failures)
    om_p = collect("om_rain_prob", date_chunks(start, end, 60),
                   om_request(["precipitation_probability"], OM_HIST, "om_rainprob"), om_frame, failures)
    om_a = collect("om_air", date_chunks(start, end, 60),
                   om_request(["pm2_5", "pm10", "us_aqi"], OM_AIR, "om_air"), om_frame, failures)
    if args.skip_ow:
        ow_a = pd.DataFrame()
        print("[SKIP] ow_air (--skip-ow)")
    else:
        ow_a = collect("ow_air", date_chunks(start, end, args.ow_chunk_days), ow_request, ow_frame, failures)

    frames = [f for f in (om_w, om_p, om_a, ow_a) if not f.empty]
    if not frames:
        sys.exit("No data collected. See the failures above.")
    df = pd.concat(frames, axis=1)

    full_index = pd.date_range(datetime(start.year, start.month, start.day),
                               datetime(end.year, end.month, end.day, 23), freq="h", name="time_utc")
    df = df.reindex(full_index)  # exposes any missing hours as NaN rows

    out_of_range = {}
    for col, (lo, hi) in RANGES.items():
        if col in df:
            mask = (df[col] < lo) | (df[col] > hi)
            out_of_range[col] = int(mask.sum())
            df.loc[mask, col] = float("nan")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV)

    corr = None
    if "om_pm2_5" in df and "ow_pm2_5" in df:
        corr = df["om_pm2_5"].corr(df["ow_pm2_5"])
    report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": [start.isoformat(), end.isoformat()],
        "rows": len(df),
        "missing_per_column": {c: int(df[c].isna().sum()) for c in df},
        "out_of_range_set_to_nan": out_of_range,
        "failed_chunks": failures,
        "pm2_5_correlation_openmeteo_vs_openweather": None if corr is None else round(float(corr), 3),
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\nWrote {len(df)} rows x {df.shape[1]} columns -> {OUT_CSV}")
    print("Missing values per column:")
    for col, n in report["missing_per_column"].items():
        print(f"  {col:32} {n}")
    if any(out_of_range.values()):
        print("Out-of-range values set to NaN:", {k: v for k, v in out_of_range.items() if v})
    if corr is not None:
        print(f"PM2.5 correlation, Open-Meteo vs OpenWeather: {corr:.3f}")
    if failures:
        print(f"\n{len(failures)} chunk(s) failed. Re-run to retry them (finished chunks are cached).")


if __name__ == "__main__":
    main()