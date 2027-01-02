"""LSTM vs naive baseline for 24-hour-ahead forecasts.

One network forecasts all targets from the past 48 hours. It predicts the CHANGE
from the current value. Early stopping uses the last 10% of the training period,
so the scoring period is never used to choose the model.

Usage:  python train_lstm.py
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn

CSV = "data/features_preview.csv"
VAL_START = pd.Timestamp("2026-05-19 04:00", tz="UTC")
VAL_END = pd.Timestamp("2026-12-23 23:00", tz="UTC")
H, WINDOW, BATCH = 24, 48, 256
TARGETS = ["us_aqi", "temperature_c", "humidity_pct", "uv_index", "precip_mm",
           "rain_prob_pct", "wind_speed_kmh", "wind_dir_deg"]
INPUTS = ["temperature_c", "humidity_pct", "precip_mm", "wind_speed_kmh", "uv_index",
          "pm2_5", "pm10", "us_aqi", "wind_dir_sin", "wind_dir_cos",
          "hour_sin", "hour_cos", "month_sin", "month_cos"]
SCALAR = TARGETS[:-1]

torch.manual_seed(42)
df = pd.read_csv(CSV, parse_dates=["time_utc"]).set_index("time_utc").sort_index().asfreq("h")

now = df[SCALAR].copy()
future = pd.DataFrame({c: df[f"target_{c}"] for c in SCALAR})
for fn, col in ((np.sin, "wind_dir_sin"), (np.cos, "wind_dir_cos")):
    now[col] = df[col]
    future[col] = fn(np.radians(df["target_wind_dir_deg"]))
change = future - now

train_all = df.index < VAL_START - pd.Timedelta(hours=H)
stop_start = df.index[train_all][int(train_all.sum() * 0.9)]
fit_mask = df.index < stop_start - pd.Timedelta(hours=H)
stop_mask = train_all & (df.index >= stop_start)
val_mask = (df.index >= VAL_START) & (df.index <= VAL_END)

# scaling uses training rows only
mean, std = df.loc[fit_mask, INPUTS].mean(), df.loc[fit_mask, INPUTS].std()
x = torch.tensor(((df[INPUTS] - mean) / std).fillna(0).to_numpy(), dtype=torch.float32)
scale = change[fit_mask].std()
y = torch.tensor((change / scale).to_numpy(), dtype=torch.float32)


def origins(mask, need_target=True):
    idx = np.flatnonzero(mask)
    idx = idx[idx >= WINDOW - 1]
    if need_target:
        idx = idx[(~torch.isnan(y[idx])).any(1).numpy()]
    return torch.tensor(idx)


def windows(idx):
    return x[idx[:, None] + torch.arange(-WINDOW + 1, 1)]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(len(INPUTS), 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(64, change.shape[1]))

    def forward(self, seq):
        return self.head(self.lstm(seq)[0][:, -1])


def loss_fn(pred, true):
    mask = ~torch.isnan(true)  # some targets are missing (rain probability)
    return ((pred[mask] - true[mask]) ** 2).mean()


def predict(net, idx):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(windows(part)) for part in idx.split(1024)])


net = Net()
opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
fit_idx, stop_idx = origins(fit_mask), origins(stop_mask)
best, best_state, bad = float("inf"), None, 0
for epoch in range(1, 31):
    net.train()
    for part in fit_idx[torch.randperm(len(fit_idx))].split(BATCH):
        opt.zero_grad()
        loss_fn(net(windows(part)), y[part]).backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    score = loss_fn(predict(net, stop_idx), y[stop_idx]).item()
    print(f"epoch {epoch:2}  early-stop loss {score:.4f}", flush=True)
    if score < best:
        best, best_state, bad = score, copy.deepcopy(net.state_dict()), 0
    else:
        bad += 1
        if bad == 5:
            break
net.load_state_dict(best_state)

Path("models").mkdir(exist_ok=True)
torch.save({"state": best_state, "mean": mean.to_dict(), "std": std.to_dict(),
            "scale": scale.to_dict(), "inputs": INPUTS, "window": WINDOW}, "models/lstm.pt")

val_idx = origins(val_mask, need_target=False)
times = df.index[val_idx.numpy()]
delta = pd.DataFrame(predict(net, val_idx).numpy(), index=times, columns=change.columns)
forecast = now.loc[times] + delta * scale

for name in TARGETS:
    truth_all = df.loc[times, f"target_{name}"]
    va = truth_all.notna() & df.loc[times, name].notna()
    truth, naive = truth_all[va].to_numpy(), df.loc[times, name][va].to_numpy()
    if name == "wind_dir_deg":
        pred = np.degrees(np.arctan2(forecast["wind_dir_sin"], forecast["wind_dir_cos"])) % 360
        pred = pred[va].to_numpy()
    else:
        pred = forecast[name][va].to_numpy()

    for label, p in (("naive", naive), ("lstm", pred)):
        if name == "wind_dir_deg":
            err = (p - truth + 180) % 360 - 180
            rmse, mae, r2 = np.sqrt(np.mean(err**2)), np.mean(np.abs(err)), np.nan
        else:
            rmse = np.sqrt(mean_squared_error(truth, p))
            mae, r2 = mean_absolute_error(truth, p), r2_score(truth, p)
        print(f"{name:16} {label:6} RMSE={rmse:8.2f} MAE={mae:8.2f} R2={r2:6.2f} rows={int(va.sum())}")