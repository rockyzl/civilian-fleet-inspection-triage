"""Build a standalone interactive report from the measured benchmark."""

import csv
import json
from pathlib import Path


def lab_data():
    lab = Path("lab")
    folder = lab / "results"

    def read(name):
        return json.loads((folder / name).read_text())

    test = read("machine_examples.json")
    for item in test:
        item["id"] = item["unit"]
    with (folder / "validation.csv").open(newline="") as f:
        example = [
            dict(
                cycle=int(row["cycle"]),
                actual=int(row["actual"]),
                distRF_mean=float(row["distRF_mean"]),
                distRF_p30=float(row["distRF_p30"]),
            )
            for row in csv.DictReader(f)
            if int(row["unit"]) == 70
        ]
    assert len(example) == 4 and len(test) == 100
    return dict(
        test=test,
        plans=read("plans.json"),
        scores=read("scores.json"),
        validationExample=example,
        trace=json.loads((lab / "trace.json").read_text()),
    )


def main():
    results = Path("results")
    payload = {
        "metrics": json.loads((results / "metrics.json").read_text()),
        "cases": json.loads((results / "cases.json").read_text())["cases"],
        "truth": json.loads((results / "truth.json").read_text()),
        "walkthrough": json.loads((results / "walkthrough.json").read_text()),
    }
    services = results / "integration.json"
    payload["services"] = json.loads(services.read_text()) if services.exists() else {}
    comparison = results / "model-comparison/comparison.json"
    comparison_cases = results / "model-comparison/predictions.csv"
    if comparison.exists() and comparison_cases.exists():
        payload["comparison"] = json.loads(comparison.read_text())
        with comparison_cases.open(newline="") as file:
            payload["comparison_predictions"] = list(csv.DictReader(file))
    data = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = Path("demo.template.html").read_text().replace("__PAYLOAD__", data)
    forecasts = lab_data()
    for case, row in zip(payload["cases"], forecasts["test"], strict=True):
        assert int(case["engine"].split("-")[1]) == row["unit"]
        assert payload["truth"][case["engine"]] == row["actual"]
        assert case["cycles"] == row["cycle"]
    records = json.dumps(forecasts, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    page = page.replace("__LAB_DATA__", records)
    page = page.replace("__DASHBOARD_CSS__", Path("lab/dashboard.css").read_text())
    page = page.replace("__DASHBOARD_JS__", Path("lab/dashboard.js").read_text())
    Path("index.html").write_text(page)


if __name__ == "__main__":
    main()
