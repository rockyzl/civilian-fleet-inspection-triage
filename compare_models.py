"""Compare three tree ensembles on the same NASA FD001 holdout and planning case."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor, __version__ as xgboost_version

from benchmark import SEED, SENSORS, URGENT, classifier, features, load_data, regressor, scores, write_json
from planning import plan


def benchmark(data, original, out):
    train, test, truth = load_data(data)
    sensors = [sensor for sensor in SENSORS if train[sensor].std() > 1e-7]
    train_features = features(train, sensors)
    last_test_features = features(test, sensors).groupby("unit").tail(1)
    training_life = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    selected_rows = train["cycle"].mod(5).eq(0) | training_life.eq(0)
    columns = train_features.columns.drop("unit")
    x_train = train_features.loc[selected_rows, columns]
    x_test = last_test_features[columns]
    y_train = training_life.loc[selected_rows]
    urgent_test = truth <= URGENT

    reference_cases = json.loads((original / "cases.json").read_text())["cases"]
    reference_scores = json.loads((original / "metrics.json").read_text())
    expected_ids = [f"FD001-{n:03d}" for n in last_test_features["unit"]]
    assert [case["engine"] for case in reference_cases] == expected_ids

    forest_params = {
        "n_estimators": 300, "min_samples_leaf": 3,
        "max_features": 0.8, "n_jobs": 4, "random_state": SEED,
    }
    xgb_params = {
        "max_depth": 4, "learning_rate": 0.1, "min_child_weight": 5,
        "reg_lambda": 1.0, "tree_method": "hist", "device": "cpu",
        "n_jobs": 4, "random_state": SEED,
    }
    models = {
        "HGB": (regressor, classifier),
        "RF": (
            lambda x, y: RandomForestRegressor(**forest_params).fit(x, y),
            lambda x, y: RandomForestClassifier(**forest_params).fit(x, y.le(URGENT)),
        ),
        "XGBoost": (
            lambda x, y: XGBRegressor(n_estimators=180, objective="reg:squarederror", **xgb_params).fit(x, y),
            lambda x, y: XGBClassifier(n_estimators=140, objective="binary:logistic", **xgb_params).fit(
                x, y.le(URGENT).astype(int)
            ),
        ),
    }

    predictions, metrics = {}, {}
    slices = {
        "0–30 cycles": truth <= 30,
        "31–79 cycles": (truth > 30) & (truth < 80),
        "80+ cycles": truth >= 80,
    }
    for name, (fit_regression, fit_classification) in models.items():
        start = perf_counter()
        life_model = fit_regression(x_train, y_train)
        risk_model = fit_classification(x_train, y_train)
        fit_seconds = perf_counter() - start
        life = life_model.predict(x_test).clip(min=0)
        risk = risk_model.predict_proba(x_test)[:, 1].astype(float)
        predictions[name] = (life, risk)

        plans = plan([{**case, "risk": round(float(p), 8)} for case, p in zip(reference_cases, risk)])
        for row in plans.values():
            chosen = set(row["engines"])
            row["urgent_cases"] = [e for e, is_urgent in zip(expected_ids, urgent_test) if e in chosen and is_urgent]
            row["observed_urgent_captured"] = len(row["urgent_cases"])
        if name == "HGB":
            assert scores(truth, life, risk) == reference_scores["models"]["sensor_model"]
            assert plans["constrained_risk"]["engines"] == reference_scores["plans"]["constrained_risk"]["engines"]

        high_risk = risk >= 0.9
        metrics[name] = {
            **scores(truth, life, risk),
            "bias_cycles": round(float(np.mean(life - truth)), 4),
            "fit_seconds": round(fit_seconds, 3),
            "rul_slices": {
                label: {
                    "n": int(mask.sum()),
                    "mae_cycles": round(float(np.mean(np.abs(life[mask] - truth[mask]))), 4),
                    "bias_cycles": round(float(np.mean(life[mask] - truth[mask])), 4),
                }
                for label, mask in slices.items()
            },
            "risk_at_least_90_percent": {
                "n": int(high_risk.sum()),
                "observed_urgent": int(np.sum(high_risk & urgent_test)),
            },
            "plans": plans,
        }

    # Pair the same engines in each resample so common case difficulty cancels.
    rng = np.random.default_rng(2026)
    engine_resamples = rng.integers(0, len(truth), size=(5000, len(truth)))
    comparisons = {}
    for a, b in [("RF", "HGB"), ("XGBoost", "HGB"), ("XGBoost", "RF")]:
        delta = np.abs(predictions[a][0] - truth) - np.abs(predictions[b][0] - truth)
        limits = np.quantile(delta[engine_resamples].mean(axis=1), [0.025, 0.975])
        comparisons[f"{a} minus {b}"] = {
            "mae_difference_cycles": round(float(delta.mean()), 4),
            "paired_bootstrap_95_percent": np.round(limits, 4).tolist(),
        }

    summary = {
        "protocol": {
            "train_engines": int(train["unit"].nunique()),
            "test_engines": len(truth),
            "train_snapshots": len(x_train),
            "feature_count": len(columns),
            "urgent_cases": int(urgent_test.sum()),
            "urgency_cycles": URGENT,
            "seed": SEED,
            "tuning": "Fixed configurations, no search or held-out tuning",
            "scikit_learn": sklearn_version,
            "xgboost": xgboost_version,
            "RF_parameters": forest_params,
            "XGBoost_parameters": {**xgb_params, "regression_trees": 180, "classification_trees": 140},
        },
        "metrics": metrics,
        "mae_pairwise_intervals": comparisons,
    }
    write_json(out / "comparison.json", summary)
    with (out / "predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["engine", "true_cycles_remaining", "urgent"] + [
            f"{name}_{field}" for name in models for field in ("predicted_cycles_remaining", "urgent_probability")
        ])
        for i, engine in enumerate(expected_ids):
            writer.writerow([engine, int(truth[i]), bool(urgent_test[i])] + [
                round(float(values[i]), 8) for name in models for values in predictions[name]
            ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cmapss-pinned.zip"))
    parser.add_argument("--original", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results/model-comparison"))
    args = parser.parse_args()
    benchmark(args.data, args.original, args.out)
