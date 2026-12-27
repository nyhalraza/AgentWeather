"""AgentWeather: first data pull and coverage probe for Rawalpindi.

What it does
- Calls OpenWeather (air pollution history/forecast, current weather, 5-day
  forecast, One Call 3.0 timemachine) and AQICN (one fixed Rawalpindi station).
- Saves raw OpenWeather JSON to data/raw/.
- Prints a coverage table: which of the metrics each source returned, split into
  LIVE (for hourly runs) and HISTORY (for the training backfill).

Setup (PowerShell)
    pip install requests
    $env:OPENWEATHER_API_KEY="..."
    $env:AQICN_TOKEN="..."
    $env:AQICN_STATION="A576574"   # optional; default is DC Office Rawalpindi

AQICN's terms say its data may not be redistributed as cached or archived data,
so this script does NOT save AQICN responses to disk.
"""

import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from dotenv import load_dotenv
import requests

load_dotenv()
CITY = "Rawalpindi"
LAT, LON = 33.5651, 73.0169  # approximate city centre
MAX_STATION_KM = 50  # reject an AQICN station farther than this from the city
OW_KEY = os.getenv("OPENWEATHER_API_KEY")
AQICN_TOKEN = os.getenv("AQICN_TOKEN")
AQICN_STATION = os.getenv("AQICN_STATION", "A576574")  # DC Office Rawalpindi

RAW_DIR = Path("data/raw")
HEADERS = {"User-Agent": "agentweather-student-project/0.1"}
TIMEOUT = 20
OW_AIR_EARLIEST = datetime(2020, 11, 27, tzinfo=timezone.utc)  # per OpenWeather docs
STAMP = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

METRICS = ["AQI", "temperature", "precipitation", "rain probability",
           "humidity", "UV index", "wind speed", "wind direction"]


def get_json(url, params, timeout=TIMEOUT):
    """GET with a timeout. One retry only for timeouts and 5xx errors.
    Returns (data, error). Never raises, never prints the API key."""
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
            return None, f"HTTP {r.status_code}"
        try:
            return r.json(), None
        except ValueError:
            return None, "invalid JSON"
    return None, "failed"


def save_raw(name, data):
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / f"{STAMP}_{name}.json"
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def ow(path, timeout=TIMEOUT, **extra):
    params = {"lat": LAT, "lon": LON, "appid": OW_KEY, **extra}
    return get_json(f"https://api.openweathermap.org/{path}", params, timeout)


def unix(dt):
    return int(dt.timestamp())


def km_between(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def report(label, error, detail):
    status = "OK  " if error is None else "FAIL"
    print(f"[{status}] {label}: {error if error else detail}")


def probe_openweather():
    live, hist = {}, {}
    now = datetime.now(timezone.utc)

    # 1. Air pollution history: earliest day (long timeout, old data can be slow)
    data, err = ow("data/2.5/air_pollution/history", timeout=60,
                   start=unix(OW_AIR_EARLIEST), end=unix(OW_AIR_EARLIEST + timedelta(days=1)))
    report("air history, first day (2020-11-27)", err,
           f"{len(data['list'])} hourly rows" if data else "")
    if data and data["list"]:
        save_raw("ow_air_history_first_day", data)
        hist["AQI"] = "air history, from 2020-11-27"

    # 2. Air pollution history: last 24h
    data, err = ow("data/2.5/air_pollution/history",
                   start=unix(now - timedelta(hours=24)), end=unix(now))
    report("air history, last 24h", err, f"{len(data['list'])} hourly rows" if data else "")
    if data and data["list"]:
        save_raw("ow_air_history_last_24h", data)
        print("       fields:", sorted(data["list"][-1]["components"]), "+ main.aqi (scale 1-5)")
        live["AQI"] = "air pollution API"
        hist.setdefault("AQI", "air history (start date unconfirmed)")

    # 3. Air pollution forecast
    data, err = ow("data/2.5/air_pollution/forecast")
    report("air forecast", err, f"{len(data['list'])} hourly rows" if data else "")
    if data:
        save_raw("ow_air_forecast", data)

    # 4. Current weather (free)
    data, err = ow("data/2.5/weather", units="metric")
    report("current weather", err, "ok" if data else "")
    if data:
        save_raw("ow_current_weather", data)
        main_keys, wind = data.get("main", {}), data.get("wind", {})
        print("       main keys:", sorted(main_keys), "| wind:", sorted(wind))
        for metric, ok in [("temperature", "temp" in main_keys),
                           ("humidity", "humidity" in main_keys),
                           ("wind speed", "speed" in wind),
                           ("wind direction", "deg" in wind)]:
            if ok:
                live[metric] = "current weather"

    # 5. 5-day / 3-hour forecast (free)
    data, err = ow("data/2.5/forecast", units="metric")
    report("5-day/3-hour forecast", err, f"{len(data['list'])} rows" if data else "")
    if data:
        save_raw("ow_forecast_5day", data)
        has_pop = any("pop" in row for row in data["list"])
        has_rain = any("rain" in row for row in data["list"])
        print(f"       pop present: {has_pop} | rain volume present (any 3h slot): {has_rain}")
        if has_pop:
            live["rain probability"] = "5-day forecast (pop)"
        if has_rain:
            live["precipitation"] = "5-day forecast (rain mm)"

    # 6. One Call 3.0 timemachine (needs the separate "One Call by Call" subscription)
    data, err = ow("data/3.0/onecall/timemachine", dt=unix(now - timedelta(days=30)), units="metric")
    report("One Call 3.0 timemachine (30 days ago)", err, "ok" if data else "")
    if err == "HTTP 401":
        print("       -> subscribe to 'One Call by Call' on your OpenWeather account "
              "and use the same key.")
    if data and data.get("data"):
        save_raw("ow_timemachine_sample", data)
        print("       data points returned for this one call:", len(data["data"]))
        keys = sorted(data["data"][0])
        print("       fields:", keys)
        for metric, field in [("temperature", "temp"), ("humidity", "humidity"),
                              ("UV index", "uvi"), ("wind speed", "wind_speed"),
                              ("wind direction", "wind_deg"), ("precipitation", "rain")]:
            if field in keys:
                hist[metric] = "One Call timemachine"
        if "rain" not in keys:
            print("       (no 'rain' key: it may appear only when it was raining)")
    return live, hist


def probe_aqicn():
    if not AQICN_TOKEN:
        print("[SKIP] AQICN: set AQICN_TOKEN")
        return {}
    data, err = get_json(f"https://api.waqi.info/feed/{AQICN_STATION}/", {"token": AQICN_TOKEN})
    if err or data.get("status") != "ok":
        report(f"AQICN station {AQICN_STATION}", err or f"status={data.get('status')}", "")
        return {}
    d = data["data"]
    geo = d.get("city", {}).get("geo") or [None, None]
    name = d.get("city", {}).get("name", "unknown")
    report(f"AQICN station {AQICN_STATION}", None,
           f"{name} | AQI {d.get('aqi')} | time {d.get('time', {}).get('s')}")
    if geo[0] is None:
        print("       WARNING: station has no coordinates, cannot check distance. Not used.")
        return {}
    dist = km_between(LAT, LON, float(geo[0]), float(geo[1]))
    print(f"       distance from {CITY}: {dist:.1f} km")
    if dist > MAX_STATION_KM:
        print(f"       WARNING: more than {MAX_STATION_KM} km away. Not used. Try another station ID.")
        return {}
    iaqi = d.get("iaqi", {})
    forecast = d.get("forecast", {}).get("daily", {})
    print("       current fields (iaqi):", sorted(iaqi))
    print("       daily forecast fields:", sorted(forecast))
    print("       no historical endpoint in the API; history is by request form only.")
    found = {"AQI": "station AQI"}
    for metric, key in [("temperature", "t"), ("humidity", "h"),
                        ("wind speed", "w"), ("wind direction", "wd")]:
        if key in iaqi:
            found[metric] = f"station '{key}'"
    if "uvi" in forecast:
        found["UV index"] = "daily forecast"
    return found


def main():
    if not OW_KEY:
        sys.exit("Set OPENWEATHER_API_KEY first.")
    print(f"=== AgentWeather probe for {CITY} ({LAT}, {LON}) at {STAMP} ===\n")
    print("--- OpenWeather ---")
    ow_live, ow_hist = probe_openweather()
    print("\n--- AQICN ---")
    aq_live = probe_aqicn()

    print("\n=== Coverage (what actually came back) ===")
    print(f"{'metric':18}{'OW live':26}{'OW history':32}{'AQICN live':20}")
    for m in METRICS:
        print(f"{m:18}{ow_live.get(m, '-'):26}{ow_hist.get(m, '-'):32}{aq_live.get(m, '-'):20}")
    print("\n'-' means not returned in this run. Rain probability is forecast-only.")


if __name__ == "__main__":
    main()