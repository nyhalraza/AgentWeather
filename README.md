# AgentWeather

A serverless machine learning pipeline that forecasts six weather and air-quality metrics for **Rawalpindi, Pakistan**, 24 hours ahead. Features and models live in Hopsworks, jobs run on GitHub Actions, and a LangGraph agent layer will write forecasts, alerts and a news-style weather report.

**Status: in progress.** The data pipeline is done. Ingestion, models, agents and the dashboard are still to build.

**Dashboard:** [TO FILL: deployed URL]

## What it forecasts

AQI, temperature (°C), precipitation (mm and rain probability), humidity (%), UV index, and wind (speed and direction), each 24 hours ahead.

## Status

- [x] Check which data sources cover the metrics, and how far back they go
- [x] Historical backfill: 3 years of hourly data
- [x] Feature engineering: time features, rate of change, rolling means, 24 h lags, 24 h-ahead targets
- [x] Feature Store: raw and feature tables in Hopsworks, checked after upload
- [x] EDA for each metric
- [ ] Hourly ingestion with GitHub Actions
- [ ] Training: statistical, classical ML and LSTM models against a naive baseline, with a model registry
- [ ] SHAP/LIME explanations
- [ ] LangGraph agents: Forecast, Alert, Weather Report, Drift
- [ ] Logs: forecast ledger, agent call log, drift log
- [ ] Streamlit dashboard
- [ ] Final report

## Planned architecture

```mermaid
flowchart LR
    A[Open-Meteo, OpenWeather, AQICN] --> B[Hourly feature pipeline<br/>GitHub Actions]
    B --> C[(Hopsworks<br/>Feature Store)]
    C --> D[Daily training<br/>GitHub Actions]
    D --> E[(Model Registry)]
    C --> F[LangGraph agents<br/>forecast, alert, report, drift]
    E --> F
    F --> C
    C --> G[Streamlit dashboard]
```

## Data sources

| Source | Used for | Notes |
|---|---|---|
| [Open-Meteo](https://open-meteo.com/) | Training and live data: temperature, humidity, precipitation, rain probability, wind, UV, PM2.5, PM10, US AQI | Free, no key. History comes from archived model forecasts, not station readings. |
| [OpenWeather](https://openweathermap.org/api) | Live weather and air pollution | Its history endpoint was unreliable (504s and timeouts), so it is not used for training. |
| [AQICN](https://aqicn.org/api/) | Live cross-check of AQI from one station (DC Office Rawalpindi, ID A576574) | PM2.5 and PM10 only. No history endpoint. Its terms restrict caching or archiving, so it is not used for training. |

## Data so far

- 26,280 hourly rows (3 years), 2023-12-26 to 2026-12-24, all times in UTC
- 60 columns: current values, time features, rate of change, rolling means, 24 h lags, 8 targets
- Rain probability only exists from 2024-04-25, so the rain model trains on the later period only
- Gaps of up to 3 hours are filled by linear interpolation. Longer gaps stay empty. The backfill had no gaps to fill.
- Features use only the current and earlier hours. Each target is the value 24 hours later. The naive baseline is the current value.

## Setup

```
git clone <your-repo-url>
cd AgentWeather
python -m venv venv
venv\Scripts\activate          # Windows. On Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env         # Mac/Linux: cp .env.example .env
```

Then open `.env` and fill in your keys. Python version: [TO FILL: output of `python --version`].

| Variable | Where to get it |
|---|---|
| `OPENWEATHER_API_KEY` | openweathermap.org (free account) |
| `AQICN_TOKEN` | aqicn.org/data-platform/token |
| `AQICN_STATION` | Optional. Defaults to the Rawalpindi station A576574. |
| `HOPSWORKS_API_KEY` | Hopsworks account settings, then API Keys |
| `GROQ_API_KEY` | console.groq.com (used later by the agents) |

## Scripts

| File | What it does |
|---|---|
| `pull_first_data.py` | Probes OpenWeather and AQICN and prints which metrics each returns |
| `probe_open_meteo.py` | Same check for Open-Meteo, including how far back history goes |
| `backfill.py` | Downloads hourly history to `data/backfill_hourly.csv` (`--days`, `--skip-ow`) |
| `ow_history_diagnose.py` | Diagnostic that showed when OpenWeather history fails |
| `hopsworks_hello.py` | Connection test for Hopsworks |
| `features.py` | Feature engineering, shared by the backfill and the future hourly job |
| `load_backfill.py` | Builds features and writes `raw_observations` and `weather_features` to Hopsworks (`--dry-run` to preview) |
| `check_hopsworks.py` | Reads the tables back and checks row counts |

Run order for the data pipeline:

```
python backfill.py --days 1095 --skip-ow
python load_backfill.py --dry-run
python load_backfill.py
python check_hopsworks.py
```

## Issues found and fixed

- A coordinate lookup on AQICN returned a station in Delhi, about 650 km away. Fixed with a fixed station ID and a distance check that rejects stations over 50 km away.
- OpenWeather's history endpoint failed with 504 errors and timeouts. Fixed by training on Open-Meteo and keeping OpenWeather live-only.
- Rain probability is missing before 2024-04-25. Handled by training the rain model only on later data, not by filling in values.

## Credits

Weather and air-quality data by [Open-Meteo.com](https://open-meteo.com/) (attribution required; air quality data from CAMS, the Copernicus Atmosphere Monitoring Service). Live data also from OpenWeather and AQICN.

## License

MIT. See [LICENSE](LICENSE).