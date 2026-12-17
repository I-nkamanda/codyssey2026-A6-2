"""Train a GRU on UCI household daily active power, using causal one-day evaluation."""
import argparse
import copy
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

SEED = 42
WINDOW = 28


def daily_power(path):
    with ZipFile(path) as archive:
        with archive.open("household_power_consumption.txt") as stream:
            table = pd.read_csv(stream, sep=";", usecols=["Date", "Global_active_power"],
                                na_values="?", dtype={"Global_active_power": float})
    dates = pd.to_datetime(table["Date"], dayfirst=True, format="%d/%m/%Y")
    groups = table["Global_active_power"].groupby(dates).agg(["mean", "count"]).asfreq("D")
    observed = groups["mean"].where(groups["count"] >= 720)
    return observed.loc[observed.first_valid_index():observed.last_valid_index()]


def errors(actual, forecast):
    delta = forecast - actual
    return {"mae": float(np.abs(delta).mean()), "rmse": float(np.sqrt((delta**2).mean())),
            "mape": float((np.abs(delta) / np.abs(actual)).mean() * 100)}


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(1, 16, batch_first=True)
        self.output = nn.Linear(16, 1)

    def forward(self, series):
        states, _ = self.gru(series)
        return self.output(states[:, -1]).squeeze(1)


def run(path, output, epochs):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    actual = daily_power(path)
    causal = actual.ffill()
    n = len(actual)
    train_end, validation_end = int(n*.7), int(n*.8)
    if train_end <= WINDOW or validation_end >= n:
        raise ValueError("Insufficient chronological coverage.")
    indices = np.arange(n)
    usable = (indices >= WINDOW) & actual.notna().to_numpy() & (actual.fillna(0).to_numpy() > 0)
    train = np.flatnonzero(usable & (indices < train_end))
    valid = np.flatnonzero(usable & (indices >= train_end) & (indices < validation_end))
    test = np.flatnonzero(usable & (indices >= validation_end))
    dates = actual.index[test]
    test_actual = actual.iloc[test].to_numpy()
    # Every baseline uses prior observations only; none learns on the test segment.
    past = causal.shift(1)
    baselines = {"Naive": past, "SMA7": past.rolling(7).mean(), "EMA0.3": past.ewm(alpha=.3, adjust=False).mean()}
    predictions = {name: prediction.iloc[test].to_numpy() for name, prediction in baselines.items()}
    metrics = {name: errors(test_actual, pred) for name, pred in predictions.items()}
    print("Baseline test metrics before training:", metrics, flush=True)

    mean, std = actual.iloc[:train_end].mean(), actual.iloc[:train_end].std(ddof=0)
    values = ((causal - mean) / std).to_numpy()
    # Row i of this view begins at day i and ends at day i+WINDOW-1.
    windows = np.lib.stride_tricks.sliding_window_view(values, WINDOW)

    def tensors(positions):
        past_windows = windows[positions-WINDOW]
        targets = ((actual.iloc[positions].to_numpy() - mean) / std)
        return (torch.tensor(past_windows, dtype=torch.float32).unsqueeze(-1),
                torch.tensor(targets, dtype=torch.float32))

    xtrain, ytrain = tensors(train)
    xvalid, yvalid = tensors(valid)
    xtest, _ = tensors(test)
    model = Forecast()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.002)
    loss_fn = nn.MSELoss()
    history, best = [], None
    for index in range(epochs):
        model.train()
        for start in range(0, len(xtrain), 64):
            optimizer.zero_grad()
            loss = loss_fn(model(xtrain[start:start+64]), ytrain[start:start+64])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            training = float(loss_fn(model(xtrain), ytrain))
            validation = float(loss_fn(model(xvalid), yvalid))
        history.append({"epoch": index+1, "train_loss": training, "validation_loss": validation})
        if best is None or validation < best[0]:
            best = (validation, index+1, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    model.eval()
    with torch.no_grad():
        predictions["GRU"] = model(xtest).numpy() * std + mean
    metrics["GRU"] = errors(test_actual, predictions["GRU"])
    best_baseline = min(baselines, key=lambda name: metrics[name]["mae"])

    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for key in ("train_loss", "validation_loss"):
        ax.plot([row["epoch"] for row in history], [row[key] for row in history], label=key.replace("_"," "))
    ax.axvline(best[1], linestyle=":", color="#777")
    ax.set(xlabel="Epoch", ylabel="MSE on standardized values", title="GRU learning curves")
    ax.legend()
    fig.savefig(output / "series_learning_curves.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8), layout="constrained")
    ax.plot(dates, test_actual, color="#29303b", lw=1.2, label="Actual")
    ax.plot(dates, predictions["GRU"], color="#b35326", lw=1.2, label="GRU")
    ax.plot(dates, predictions[best_baseline], color="#268478", alpha=.75, lw=1,
            label=f"Best baseline by test MAE ({best_baseline})")
    ax.set(xlabel="Test date", ylabel="Mean active power (kW)", title="One-day-ahead forecast and actual")
    ax.legend()
    fig.savefig(output / "series_forecast.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), layout="constrained")
    for ax, key in zip(axes, ("mae", "rmse")):
        ax.bar(list(metrics), [row[key] for row in metrics.values()], color=["#558178"]*3+["#b35326"])
        ax.set(ylabel=f"{key.upper()} (kW)", title=key.upper())
    fig.savefig(output / "series_baselines.png", dpi=145)
    plt.close(fig)
    pd.DataFrame({"actual_kw": test_actual, **predictions}, index=dates).to_csv(
        output / "series_predictions.csv", index_label="date", lineterminator="\n")
    report = {"observed_period": [str(actual.index[0].date()), str(actual.index[-1].date())],
              "calendar_days": n, "window_days": WINDOW, "missing_days": int(actual.isna().sum()),
              "train_end": str(actual.index[train_end-1].date()),
              "validation_end": str(actual.index[validation_end-1].date()),
              "scored_rows": [len(train),len(valid),len(test)], "test_period": [str(dates[0].date()),str(dates[-1].date())],
              "training_mean_kw": float(mean), "training_std_kw": float(std), "metrics": metrics,
              "mae_gain_vs_best_baseline_percent": (1-metrics["GRU"]["mae"]/metrics[best_baseline]["mae"])*100,
              "best_baseline_by_mae": best_baseline, "best_epoch": best[1], "history": history}
    (output / "series_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Test:", metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uci_zip", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args.uci_zip, args.output, args.epochs)
