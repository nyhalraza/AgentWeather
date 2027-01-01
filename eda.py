"""AgentWeather: exploratory data analysis.

Reads data/backfill_hourly.csv, builds features with features.py and writes
11 PNGs plus eda_summary.json to eda/. Also scores the naive baseline
(value now = forecast for 24 h ahead) on the last 20% of hours.

Usage:  python eda.py
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import TARGET_BASE, build_features

CSV = Path("data/backfill_hourly.csv")
OUT = Path("eda")
TZ = "Asia/Karachi"
VALID_FRACTION = 0.2

LABELS = {
    "us_aqi": "US AQI",
    "temperature_c": "Temperature (°C)",
    "precip_mm": "Precipitation (mm/h)",
    "rain_prob_pct": "Rain probability (%)",
    "humidity_pct": "Humidity (%)",
    "uv_index": "UV index",
    "wind_speed_kmh": "Wind speed (km/h)",
    "wind_dir_deg": "Wind direction (°)",
}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=120)
    plt.close(fig)
    print(f"  saved {OUT / name}")


def plot_overview(df):
    cols = [c for c in LABELS if c != "wind_dir_deg"]
    daily = df[cols].resample("D").mean()
    daily["precip_mm"] = df["precip_mm"].resample("D").sum(min_count=1)
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 15), sharex=True)
    for ax, c in zip(axes, cols):
        ax.plot(daily.index, daily[c], linewidth=0.8)
        ax.set_title("Precipitation (mm/day)" if c == "precip_mm" else f"{LABELS[c]}, daily mean")
    save(fig, "01_overview.png")


def plot_metric(df, col, name):
    s = df[col].dropna()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(s, bins=40)
    axes[0].set_title(f"{LABELS[col]}: distribution")
    s.groupby(s.index.hour).mean().plot(ax=axes[1], marker="o")
    axes[1].set_title("Mean by hour (Pakistan time)")
    s.groupby(s.index.month).mean().plot(kind="bar", ax=axes[2])
    axes[2].set_title("Mean by month")
    for ax in axes[1:]:
        ax.set_xlabel("")
    save(fig, name)


def plot_precipitation(df):
    p = df["precip_mm"].dropna()
    wet = p[p > 0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].hist(wet, bins=40, log=True)
    axes[0].set_title(f"Wet hours only ({len(wet) / len(p):.1%} of hours), log count")
    p.resample("MS").sum().plot(ax=axes[1])
    axes[1].set_title("Total per month (mm)")
    (p > 0).groupby(p.index.month).mean().mul(100).plot(kind="bar", ax=axes[2])
    axes[2].set_title("Wet hours by month (%)")
    for ax in axes[1:]:
        ax.set_xlabel("")
    save(fig, "04_precipitation.png")


def plot_wind_rose(df):
    wind = df[["wind_dir_deg", "wind_speed_kmh"]].dropna()
    sector = (((wind["wind_dir_deg"] + 11.25) % 360) // 22.5).astype(int)
    share = sector.value_counts(normalize=True).reindex(range(16), fill_value=0) * 100
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.bar(np.deg2rad(np.arange(16) * 22.5), share, width=np.deg2rad(20))
    ax.set_title("Wind rose: % of hours by direction (blowing from)")
    save(fig, "09_wind_rose.png")


def plot_correlation(df):
    corr = df[list(LABELS)[:-1] + ["pm2_5", "pm10"]].corr()
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation between hourly values")
    save(fig, "10_correlation.png")


def plot_autocorrelation(df):
    lags = range(1, 73)
    fig, ax = plt.subplots(figsize=(12, 5))
    for c in [c for c in LABELS if c != "wind_dir_deg"]:
        ax.plot(lags, [df[c].autocorr(lag) for lag in lags], label=c)
    ax.axvline(24, color="gray", linestyle="--")
    ax.set_xlabel("Lag (hours)")
    ax.set_title("Autocorrelation (dashed line = 24 h forecast horizon)")
    ax.legend(ncol=4, fontsize=8)
    save(fig, "11_autocorrelation.png")


def baseline_scores(feats):
    labelled = feats[feats["target_us_aqi"].notna()]
    start = int(len(labelled) * (1 - VALID_FRACTION))
    valid = labelled.iloc[start:]
    scores = {}
    for c in TARGET_BASE:
        pair = valid[[c, f"target_{c}"]].dropna()
        if pair.empty:
            continue
        actual, pred = pair[f"target_{c}"], pair[c]
        err = pred - actual
        if c == "wind_dir_deg":
            err = (err + 180) % 360 - 180  # shortest angle, so 359 vs 1 is 2 degrees
            r2 = None
        else:
            total = ((actual - actual.mean()) ** 2).sum()
            r2 = None if total == 0 else round(float(1 - (err ** 2).sum() / total), 3)
        scores[c] = {
            "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
            "mae": round(float(err.abs().mean()), 3),
            "r2": r2,
            "rows": int(len(pair)),
        }
    period = [str(valid["time_utc"].min()), str(valid["time_utc"].max())]
    return scores, period


def main():
    if not CSV.exists():
        sys.exit(f"{CSV} not found. Run this from the project folder.")
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(CSV, index_col=0, parse_dates=True)
    feats = build_features(raw)
    df = feats.set_index("time_utc").tz_convert(TZ)

    print(f"Rows: {len(df)} | {df.index.min()} -> {df.index.max()}")
    stats = df[list(LABELS) + ["pm2_5", "pm10"]].describe().T.round(2)
    print("\nSummary statistics")
    print(stats.to_string())
    missing = df[list(LABELS)].isna().sum()
    print("\nMissing values")
    print(missing.to_string())

    print("\nPlots")
    plot_overview(df)
    plot_metric(df, "us_aqi", "02_aqi.png")
    plot_metric(df, "temperature_c", "03_temperature.png")
    plot_precipitation(df)
    plot_metric(df, "rain_prob_pct", "05_rain_probability.png")
    plot_metric(df, "humidity_pct", "06_humidity.png")
    plot_metric(df, "uv_index", "07_uv_index.png")
    plot_metric(df, "wind_speed_kmh", "08_wind_speed.png")
    plot_wind_rose(df)
    plot_correlation(df)
    plot_autocorrelation(df)

    scores, period = baseline_scores(feats)
    print(f"\nNaive baseline, provisional validation period {period[0]} -> {period[1]}")
    print(pd.DataFrame(scores).T.to_string())

    summary = {
        "rows": int(len(df)),
        "stats": json.loads(stats.to_json(orient="index")),
        "missing": {k: int(v) for k, v in missing.items()},
        "validation_period_utc": period,
        "naive_baseline": scores,
    }
    (OUT / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDone. Summary saved to {OUT / 'eda_summary.json'}")


if __name__ == "__main__":
    main()