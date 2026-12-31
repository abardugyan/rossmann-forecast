"""Compare the two models using only the Python standard library."""

import csv
from pathlib import Path
from statistics import mean, median


def load_metrics(path):
    stores = {}
    with open(path, encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            store = int(row["SKU"].removeprefix("Store_"))
            pair = stores.setdefault(store, {})
            model = row["Model"]
            if model in pair:
                raise ValueError(f"Duplicate row for {store}, {model}")
            pair[model] = [float(row[key]) for key in ("MAPE_%", "MAE", "RMSE")]
    if set(stores) != set(range(1, 31)):
        raise ValueError("Expected stores 1–30")
    if any(set(pair) != {"ARIMA", "HYBRID"} for pair in stores.values()):
        raise ValueError("Expected two models per store")
    return stores


def chart(gains):
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="724" viewBox="0 0 800 724">',
        '<rect width="800" height="724" rx="14" fill="#101d32"/>',
        '<g font-family="Arial, sans-serif" fill="#f3f6fa">',
        '<text x="30" y="37" font-size="21">Изменение MAPE по магазинам · п.п.</text>',
        '<text x="30" y="69" fill="#ffb38f">← Ошибка выросла</text>',
        '<text x="770" y="69" text-anchor="end" fill="#59dfc0">Ошибка снизилась →</text>',
        '<path d="M400 82 V700" stroke="#71819c"/>',
    ]
    scale = 275 / max(max(map(abs, gains.values())), 0.01)
    for i, store in enumerate(sorted(gains, key=gains.get, reverse=True)):
        gain = gains[store]
        y = 93 + 20 * i
        color = "#59dfc0" if gain >= 0 else "#ffb38f"
        width = abs(gain) * scale
        x = 400 - width if gain < 0 else 400
        parts.append(f'<text x="32" y="{y + 5}" font-size="14">№ {store}</text>')
        parts.append(f'<rect x="{x:.2f}" y="{y - 5}" width="{width:.2f}" height="10" rx="3" fill="{color}"/>')
        parts.append(f'<text x="765" y="{y + 5}" text-anchor="end" fill="{color}" font-size="14">{gain:+.2f}</text>')
    parts.append("</g></svg>")
    Path("comparison.svg").write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    stores = load_metrics(Path(__file__).with_name("metrics.csv"))
    for model in ("ARIMA", "HYBRID"):
        print(model, [round(mean(pair[model][i] for pair in stores.values()), 3)
                      for i in range(3)])
    for i, name in enumerate(("MAPE", "MAE", "RMSE")):
        gains = {s: round(p["ARIMA"][i] - p["HYBRID"][i], 2)
                 for s, p in stores.items()}
        print(name, "wins", sum(g > 0 for g in gains.values()),
              "ties", list(gains.values()).count(0), "median gain", median(gains.values()))
        if i == 0:
            chart(gains)
            print(sorted(gains.items(), key=lambda item: item[1]))
