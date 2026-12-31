"""Aggregate local forecasts after checking the holdout dates and sales."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def evaluate(source, folder):
    sales = pd.read_csv(source, usecols=["Store", "Date", "Sales", "Open"])
    opened = sales.loc[sales.Open == 1].sort_values("Date")
    rows = []
    for store in range(1, 31):
        series = opened.loc[opened.Store == store]
        start = int(len(series) * 0.8)
        expected = series.iloc[start:start + 30]
        forecast = pd.read_csv(folder / f"store_{store}.csv")
        if len(forecast) != 30 or forecast.date.tolist() != expected.Date.tolist():
            raise ValueError(f"Store {store}: check forecast dates")
        actual = expected.Sales.to_numpy()
        if not np.array_equal(forecast.actual, actual) or np.any(actual <= 0):
            raise ValueError(f"Store {store}: check sales before computing MAPE")
        for model in ("arima", "hybrid"):
            pred = forecast[model].to_numpy()
            if not np.isfinite(pred).all():
                raise ValueError(f"Store {store}: invalid {model} forecast")
            error = np.abs(pred - actual)
            rows.append({
                "SKU": f"Store_{store}",
                "Model": model.upper(),
                "MAPE_%": np.mean(error / actual) * 100,
                "RMSE": np.sqrt(np.mean(error ** 2)),
                "MAE": np.mean(error),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--folder", type=Path, default=Path("."))
    args = parser.parse_args()
    metrics = evaluate(args.csv, args.folder)
    metrics.to_csv("metrics.csv", float_format="%.2f", index=False)
