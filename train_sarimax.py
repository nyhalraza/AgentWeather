"""SARIMAX vs naive baseline for 24-hour-ahead forecasts.

Model: ARMA(2,1) errors plus daily and yearly sine/cosine terms as exogenous inputs
(they depend only on the clock, so they are known in advance).
Parameters are fitted on training data only. Each forecast then uses observations
up to its own hour, on the same validation rows as train_ridge.py.

Usage:  python train_sarimax.py      (may take several minutes)
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")

CSV = "data/features_preview.csv"
VAL_START = pd.Timestamp("2026-05-19 04:00", tz="UTC")
VAL_END = pd.Timestamp("2026-12-23 23:00", tz="UTC")
H = 24
TARGETS = ["us_aqi", "temperature_c", "humidity_pct", "uv_index", "precip_mm",
           "rain_prob_pct", "wind_speed_kmh", "wind_dir_deg"]

df = pd.read_csv(CSV, parse_dates=["time_utc"]).set_index("time_utc").sort_index()
df = df.asfreq("h")


def clock_terms(index):
    hours = (index - pd.Timestamp("2024-01-01", tz="UTC")) / pd.Timedelta(hours=1)
    cols = {"const": np.ones(len(index))}
    for period, harmonics in ((24, 3), (24 * 365.25, 2)):
        for k in range(1, harmonics + 1):
            angle = 2 * np.pi * k * np.asarray(hours) / period
            cols[f"sin_{int(period)}_{k}"] = np.sin(angle)
            cols[f"cos_{int(period)}_{k}"] = np.cos(angle)
    return pd.DataFrame(cols, index=index)


def forecast_24h(series):
    """Forecast of series[t + 24] made at every hour t, using data up to t only."""
    series = series.loc[series.first_valid_index():]
    X = clock_terms(series.index)
    train = series.index < VAL_START - pd.Timedelta(hours=H)
    spec = dict(order=(2, 0, 1), trend="n")
    fit = SARIMAX(series[train], exog=X[train], **spec).fit(disp=False, maxiter=100)
    if not fit.mle_retvals.get("converged", True):
        print(f"  warning: {series.name} did not fully converge")

    full = SARIMAX(series, exog=X, **spec).filter(fit.params)
    design = full.model.ssm["design"]
    step = np.linalg.matrix_power(full.model.ssm["transition"], H)
    arma_part = (design @ step @ full.filtered_state)[0]
    beta = np.asarray(fit.params[X.columns])
    clock_part = clock_terms(series.index + pd.Timedelta(hours=H)).to_numpy() @ beta
    return pd.Series(clock_part + arma_part, index=series.index)


for name in TARGETS:
    print(f"fitting {name} ...", flush=True)
    y = df[f"target_{name}"]
    va = (df.index >= VAL_START) & (df.index <= VAL_END) & y.notna() & df[name].notna()
    truth, naive = y[va].to_numpy(), df.loc[va, name].to_numpy()

    if name == "wind_dir_deg":
        rad = np.radians(df[name])
        s = forecast_24h(np.sin(rad).rename("wind_sin"))
        c = forecast_24h(np.cos(rad).rename("wind_cos"))
        pred = np.degrees(np.arctan2(s, c)) % 360
    else:
        pred = forecast_24h(df[name])
    pred = pred.reindex(df.index)[va].to_numpy()

    for label, p in (("naive", naive), ("sarimax", pred)):
        if name == "wind_dir_deg":
            err = (p - truth + 180) % 360 - 180
            rmse, mae, r2 = np.sqrt(np.mean(err**2)), np.mean(np.abs(err)), np.nan
        else:
            rmse = np.sqrt(mean_squared_error(truth, p))
            mae, r2 = mean_absolute_error(truth, p), r2_score(truth, p)
        print(f"{name:16} {label:7} RMSE={rmse:8.2f} MAE={mae:8.2f} R2={r2:6.2f} rows={int(va.sum())}")