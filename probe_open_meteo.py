"""AgentWeather: probe Open-Meteo for Rawalpindi (no API key needed).

Checks, with real calls, which of the metrics Open-Meteo returns and how far back
hourly history goes. Prints counts of non-null values per variable. Saves nothing.
Open-Meteo asks for attribution (and CAMS attribution for air-quality data): keep
that in your README and report.

    pip install requests
    python probe_open_meteo.py
"""

import time
from datetime import date, timedelta

import requests

LAT, LON = 33.5651, 73.0169
HEADERS = {"User-Agent": "agentweather-student-project/0.1"}
WEATHER = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_direction_10m"
BASE = {"latitude": LAT, "longitude": LON, "timezone": "UTC"}


def get_json(url, params, timeout=30):
    """One retry only for timeouts and 5xx. Returns (data, error). Never raises."""
    for attempt in (1, 2):
        try:
            r = requests.get(url, params={**BASE, **params}, headers=HEADERS, timeout=timeout)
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


def show(label, url, params):
    data, err = get_json(url, params)
    if err:
        print(f"[FAIL] {label}: {err}")
        return
    hourly = data.get("hourly", {})
    times = hourly.get("time", [])
    if not times:
        print(f"[FAIL] {label}: no hourly rows")
        return
    print(f"[OK  ] {label}: {len(times)} hourly rows, {times[0]} -> {times[-1]}")
    for key, values in hourly.items():
        if key != "time":
            print(f"       {key:26} {sum(v is not None for v in values)}/{len(times)} non-null")


def main():
    today = date.today()
    end = (today - timedelta(days=3)).isoformat()
    start = (today - timedelta(days=17)).isoformat()

    print("--- Historical Forecast API (archived model forecasts, from 2022) ---")
    hf = "https://historical-forecast-api.open-meteo.com/v1/forecast"
    show("last 14 days, with UV", hf, {"hourly": WEATHER + ",uv_index", "start_date": start, "end_date": end})
    show("early 2022 sample", hf, {"hourly": WEATHER + ",uv_index",
                                   "start_date": "2022-01-01", "end_date": "2022-01-07"})

    print("\n--- Historical Weather API (ERA5 reanalysis, from 1940) ---")
    show("2021 sample, no UV", "https://archive-api.open-meteo.com/v1/archive",
         {"hourly": WEATHER, "start_date": "2021-01-01", "end_date": "2021-01-07"})

    print("\n--- Air Quality API ---")
    aq = "https://air-quality-api.open-meteo.com/v1/air-quality"
    show("last 7 days + today", aq, {"hourly": "uv_index,pm2_5,pm10,us_aqi", "past_days": 7, "forecast_days": 1})
    show("late 2022 sample", aq, {"hourly": "uv_index,pm2_5,us_aqi",
                                  "start_date": "2022-09-01", "end_date": "2022-09-03"})

    print("\n--- Forecast API (live use, includes rain probability) ---")
    show("past 1 day + next 2 days", "https://api.open-meteo.com/v1/forecast",
         {"hourly": WEATHER + ",uv_index,precipitation_probability", "past_days": 1, "forecast_days": 2})


if __name__ == "__main__":
    main()