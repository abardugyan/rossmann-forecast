import csv
from statistics import mean
from pathlib import Path


def compare(path):
    with open(path, encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    models = {}
    for row in rows:
        store = int(row["SKU"].removeprefix("Store_"))
        models.setdefault(store, {})[row["Model"]] = float(row["MAPE_%"])
    if set(models) != set(range(1, 31)) or len(rows) != 60:
        raise ValueError("Expected two forecasts per store for stores 1–30")
    gains = {store: round(pair["ARIMA"] - pair["HYBRID"], 2)
             for store, pair in models.items()}
    for model in ("ARIMA", "HYBRID"):
        print(model, f"{mean(pair[model] for pair in models.values()):.2f}%")
    print("Hybrid wins:", sum(value > 0 for value in gains.values()))
    print("Best:", max(gains, key=gains.get), max(gains))
    print("Worst:", min(gains, key=gains.get), min(gains))


if __name__ == "__main__":
    compare(Path(__file__).with_name("metrics.csv"))
