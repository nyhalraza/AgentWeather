"""AgentWeather: find out when OpenWeather's air-pollution history returns HTTP 504.

Tries a grid of window sizes (1, 7, 30 days) x how old the window is (recent to
6 months). Prints status, seconds taken and rows for each call. No retries, so
you see the raw behaviour. Takes a few minutes at worst.

    $env:OPENWEATHER_API_KEY="..."
    python ow_history_diagnose.py
"""

import os
import sys
import time
from datetime import datetime, timedelta, timezone

import requests

LAT, LON = 33.5651, 73.0169
KEY = os.getenv("OPENWEATHER_API_KEY")
URL = "https://api.openweathermap.org/data/2.5/air_pollution/history"
HEADERS = {"User-Agent": "agentweather-student-project/0.1"}


def try_window(end, size_days):
    start = end - timedelta(days=size_days)
    params = {"lat": LAT, "lon": LON, "appid": KEY,
              "start": int(start.timestamp()), "end": int(end.timestamp())}
    t0 = time.time()
    try:
        r = requests.get(URL, params=params, headers=HEADERS, timeout=30)
        rows = len(r.json().get("list", [])) if r.status_code == 200 else "-"
        result = f"HTTP {r.status_code}, rows: {rows}"
    except requests.Timeout:
        result = "timeout (30 s)"
    except requests.RequestException as exc:
        result = f"error: {type(exc).__name__}"
    print(f"window {size_days:>2} day(s), ending {(datetime.now(timezone.utc) - end).days:>3} days ago: "
          f"{result}  [{time.time() - t0:.1f}s]")


def main():
    if not KEY:
        sys.exit("Set OPENWEATHER_API_KEY first.")
    now = datetime.now(timezone.utc)
    for age_days in (0, 3, 30, 180):
        for size in (1, 7, 30):
            try_window(now - timedelta(days=age_days), size)
            time.sleep(1)


if __name__ == "__main__":
    main()