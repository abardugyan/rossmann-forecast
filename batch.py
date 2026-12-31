"""Train an independent pair of models per store in separate CPU workers."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd


def load_sales(path):
    global data
    columns = ["Store", "Date", "Open", "Sales", "Promo", "StateHoliday"]
    data = pd.read_csv(path, usecols=columns, dtype={"StateHoliday": str})


def run(store):
    from forecast import forecast_hybrid, preprocess_data, tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    frame = preprocess_data(data[data.Store == store])
    result = forecast_hybrid(frame)
    if not result["lstm_trained"]:
        raise RuntimeError(f"Store {store}: LSTM training failed")
    output = pd.DataFrame({
        "date": result["dates"],
        "actual": result["actual"],
        "arima": result["arima_forecast"],
        "hybrid": result["hybrid_forecast"],
    })
    output.to_csv(f"store_{store}.csv", index=False)
    print(store, result["metrics"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    with ProcessPoolExecutor(args.workers, initializer=load_sales, initargs=(args.csv,)) as pool:
        list(pool.map(run, range(1, 31)))
