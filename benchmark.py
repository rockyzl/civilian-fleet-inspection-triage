"""Reproduce FD001 predictions and a fixed, synthetic planning experiment."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    adjusted_rand_score, average_precision_score, brier_score_loss,
    mean_absolute_error, root_mean_squared_error, roc_auc_score, silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from planning import HOUR_CAP, PART_CAPS, SLOT_CAP, plan

MIRROR = "https://codeload.github.com/edwardzjl/CMAPSSData/zip/ed40e40e38f95fcfb84a8f48972a3f22a46fbb1d"
DATA = {
    "train": ("963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8", 20631),
    "test": ("3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851", 13096),
    "RUL": ("a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca", 100),
}
SEED = 17
URGENT = 30
WINDOW = 12
WALKTHROUGH_UNIT = 56
WALKTHROUGH_SENSOR = "s4"
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3", *SENSORS]


def write_json(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n")


def load_data(path):
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        temporary = path.with_suffix(".download")
        subprocess.run(["curl", "-fsSL", "--max-time", "90", MIRROR, "-o", str(temporary)], check=True)
        temporary.replace(path)
    tables = {}
    with zipfile.ZipFile(path) as archive:
        for kind, (digest, size) in DATA.items():
            names = [n for n in archive.namelist() if Path(n).name == f"{kind}_FD001.txt"]
            if len(names) != 1:
                raise ValueError(f"Missing or duplicate {kind} file")
            raw = archive.read(names[0])
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"Unexpected {kind} checksum")
            headers = ["rul"] if kind == "RUL" else COLUMNS
            table = pd.read_csv(io.BytesIO(raw), sep=r"\s+", header=None, names=headers)
            if len(table) != size or table.isna().any().any():
                raise ValueError(f"Unexpected {kind} dimensions or missing values")
            tables[kind] = table
    for kind in ("train", "test"):
        table = tables[kind].sort_values(["unit", "cycle"]).reset_index(drop=True)
        if table["unit"].unique().tolist() != list(range(1, 101)):
            raise ValueError(f"Unexpected {kind} unit IDs")
        if not table["cycle"].eq(table.groupby("unit").cumcount() + 1).all():
            raise ValueError(f"Missing or duplicated cycles in {kind}")
        tables[kind] = table
    return tables["train"], tables["test"], tables["RUL"]["rul"].to_numpy()


def features(table, sensors):
    # All statistics are causal within the observed prefix for each engine.
    grouped = table.groupby("unit")
    mean = grouped[sensors].rolling(WINDOW, min_periods=1).mean().droplevel(0).sort_index()
    change = table[sensors] - grouped[sensors].shift(WINDOW - 1)
    return pd.concat([table[["unit", "cycle"]], mean.add_suffix("_mean"), change.add_suffix("_change")], axis=1)


def classifier(x, y):
    return HistGradientBoostingClassifier(
        max_iter=140, max_leaf_nodes=15, min_samples_leaf=25,
        l2_regularization=1.0, random_state=SEED, early_stopping=False,
    ).fit(x, y <= URGENT)


def regressor(x, y):
    return HistGradientBoostingRegressor(
        max_iter=180, max_leaf_nodes=19, min_samples_leaf=25,
        l2_regularization=1.0, random_state=SEED, early_stopping=False,
    ).fit(x, y)


def classification_trace(model, train_inputs, train_urgent, example_inputs):
    """Reconstruct the first leaf and the boosting score for the walkthrough."""
    initial_p = float(train_urgent.mean())
    initial_score = float(np.log(initial_p / (1 - initial_p)))
    stages = [float(score.item()) for score in model.staged_decision_function(example_inputs)]
    first_adjustment = stages[0] - initial_score

    # The walkthrough uses the numeric splits from the pinned scikit-learn release.
    nodes = model._predictors[0][0].nodes
    at_leaf = np.ones(len(train_inputs), dtype=bool)
    branches = []
    node = 0
    while not nodes[node]["is_leaf"]:
        split = nodes[node]
        feature = train_inputs.columns[split["feature_idx"]]
        limit = float(split["num_threshold"])
        value = float(example_inputs[feature].iloc[0])
        missing_left = bool(split["missing_go_to_left"])
        goes_left = missing_left if np.isnan(value) else value <= limit
        train_left = np.where(train_inputs[feature].isna(), missing_left, train_inputs[feature] <= limit)
        at_leaf &= train_left if goes_left else ~train_left
        branches.append({
            "feature": feature,
            "value": round(value, 6),
            "threshold": round(limit, 6),
            "branch": "left" if goes_left else "right",
        })
        node = int(split["left"] if goes_left else split["right"])

    leaf_count = int(at_leaf.sum())
    leaf_urgent = int(train_urgent[at_leaf].sum())
    expected_urgent = leaf_count * initial_p
    curvature = leaf_count * initial_p * (1 - initial_p)
    reconstructed = model.learning_rate * (leaf_urgent - expected_urgent) / (curvature + model.l2_regularization)
    assert leaf_count == nodes[node]["count"] and np.isclose(reconstructed, first_adjustment)
    return {
        "initial_probability": round(initial_p, 10),
        "initial_score": round(initial_score, 8),
        "training_urgent": int(train_urgent.sum()),
        "first_adjustment": round(first_adjustment, 8),
        "remaining_adjustments": round(stages[-1] - stages[0], 8),
        "first_leaf": {
            "branches": branches, "count": leaf_count, "urgent": leaf_urgent,
            "expected_urgent": round(expected_urgent, 6), "curvature": round(curvature, 6),
            "learning_rate": model.learning_rate, "regularization": model.l2_regularization,
        },
    }


def scores(y, life, risk):
    urgent = y <= URGENT
    return {
        "mae_cycles": round(float(mean_absolute_error(y, life)), 4),
        "rmse_cycles": round(float(root_mean_squared_error(y, life)), 4),
        "average_precision": round(float(average_precision_score(urgent, risk)), 5),
        "roc_auc": round(float(roc_auc_score(urgent, risk)), 5),
        "brier": round(float(brier_score_loss(urgent, risk)), 5),
    }


def clustering(train, test, cols):
    train = train.dropna(subset=cols)
    # One randomly selected (observed) post-window record per training engine.
    sample = train.groupby("unit", group_keys=False).sample(n=1, random_state=SEED)
    x = sample[cols].to_numpy()
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    y = scaler.transform(test[cols].to_numpy())
    base = KMeans(n_clusters=3, n_init=20, random_state=SEED).fit(x)
    labels = base.predict(y)
    alternate = KMeans(n_clusters=3, n_init=20, random_state=SEED + 1).fit(x)
    rng = np.random.default_rng(SEED)
    bootstrap_scores = []
    for _ in range(20):
        replica = KMeans(n_clusters=3, n_init=10, random_state=SEED).fit(
            x[rng.choice(len(x), size=len(x), replace=True)]
        )
        bootstrap_scores.append(adjusted_rand_score(labels, replica.predict(y)))
    return labels, {
        "counts": np.bincount(labels, minlength=3).tolist(),
        "holdout_silhouette": round(float(silhouette_score(y, labels)), 4),
        "alternate_seed_ari": round(float(adjusted_rand_score(labels, alternate.predict(y))), 4),
        "engine_bootstrap_median_ari": round(float(np.median(bootstrap_scores)), 4),
    }


def run(path, out):
    train, test, truth = load_data(path)
    sensors = [s for s in SENSORS if train[s].std() > 1e-7]
    tr = features(train, sensors)
    te = features(test, sensors).groupby("unit").tail(1)
    y = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
    # Sample every 5 cycles and the final observed cycle. Do not train on test IDs.
    sparse = train["cycle"].mod(5).eq(0) | y.eq(0)
    cols = [c for c in tr if c != "unit"]
    curves = {}
    predictions = {}
    for name, group in [("age_only", ["cycle"]), ("sensor_model", cols)]:
        fit = tr.loc[sparse, group]
        test_x = te[group]
        life_model = regressor(fit, y[sparse])
        risk_model = classifier(fit, y[sparse])
        life = life_model.predict(test_x).clip(min=0)
        risk = risk_model.predict_proba(test_x)[:, 1]
        curves[name] = scores(truth, life, risk)
        predictions[name] = (life, risk)
        if name == "sensor_model":
            sensor_life_model, sensor_risk_model = life_model, risk_model

    example_index = te.index[te["unit"].eq(WALKTHROUGH_UNIT)].item()
    example = te.loc[example_index]
    example_features = te.loc[[example_index], cols]
    readings = test.loc[test["unit"].eq(WALKTHROUGH_UNIT)].tail(WINDOW)
    training_example = train.loc[train["unit"].eq(1) & train["cycle"].eq(170)].iloc[0]
    training_remaining = int(y.at[training_example.name])
    example_life = float(sensor_life_model.predict(example_features)[0])
    life_intercept = float(y.loc[sparse].mean())
    walkthrough = {
        "engine": f"FD001-{WALKTHROUGH_UNIT:03d}",
        "window": {
            "from_cycle": int(readings["cycle"].iloc[0]),
            "through_cycle": int(readings["cycle"].iloc[-1]),
            "sensor": WALKTHROUGH_SENSOR.upper(),
            "first": round(float(readings[WALKTHROUGH_SENSOR].iloc[0]), 4),
            "last": round(float(readings[WALKTHROUGH_SENSOR].iloc[-1]), 4),
            "mean": round(float(example[f"{WALKTHROUGH_SENSOR}_mean"]), 4),
            "change": round(float(example[f"{WALKTHROUGH_SENSOR}_change"]), 4),
            "sensors_used": len(sensors),
        },
        "training_example": {
            "engine": "Training engine 001",
            "cycle": int(training_example["cycle"]),
            "failure_cycle": int(training_example["cycle"]) + training_remaining,
            "cycles_remaining": training_remaining,
        },
        "model_calculation": {
            "regression_trees": sensor_life_model.n_iter_,
            "regression_start": round(life_intercept, 8),
            "regression_adjustment": round(example_life - life_intercept, 8),
            "classification_trees": sensor_risk_model.n_iter_,
            "classification_log_odds": round(float(sensor_risk_model.decision_function(example_features)[0]), 8),
            "classification_trace": classification_trace(
                sensor_risk_model, tr.loc[sparse, cols], y.loc[sparse].le(URGENT), example_features,
            ),
        },
    }

    cluster_cols = [c for c in cols if c.endswith("_mean")]
    labels, cluster_scores = clustering(tr, te, cluster_cols)
    life, risk = predictions["sensor_model"]
    rng = np.random.default_rng(412)
    cases = []
    for unit, cycle, rul, probability, label in zip(te["unit"], te["cycle"], life, risk, labels):
        part = rng.choice(list(PART_CAPS))
        cases.append({
            "engine": f"FD001-{unit:03d}",
            "work_order": f"WO-{unit:03d}",
            "cycles": int(cycle),
            "predicted_rul": round(float(rul), 4),
            "risk": round(float(probability), 8),
            "cluster": int(label),
            "part": str(part),
            "hours": int(rng.integers(2, 7)),
            "note": f"Review simulated condition trend and stage {part} for the inspection queue.",
        })
    truth_map = dict(zip([c["engine"] for c in cases], map(int, truth)))
    plans = plan(cases)
    oracle_cases = [{**c, "risk": float(truth_map[c["engine"]] <= URGENT)} for c in cases]
    oracle_max = int(plan(oracle_cases)["constrained_risk"]["expected_urgent_cases"])
    for entry in plans.values():
        entry["observed_urgent_captured"] = sum(truth_map[key] <= URGENT for key in entry["engines"])
    labor_sensitivity = {}
    for limit in (40, 56, 72):
        labor_sensitivity[str(limit)] = {
            name: {"visits": p["inspection_count"],
                   "hours": p["inspection_hours"],
                   "captured": sum(truth_map[key] <= URGENT for key in p["engines"])}
            for name, p in plan(cases, hour_cap=limit).items()
        }
    write_json(out / "cases.json", {"schema": 1, "cases": cases})
    write_json(out / "truth.json", truth_map)
    write_json(out / "walkthrough.json", walkthrough)
    write_json(out / "metrics.json", {
        "protocol": {
            "subset": "FD001", "train_engines": 100, "test_engines": 100,
            "train_sensor_rows": len(train), "test_sensor_rows": len(test),
            "train_fit_rows": int(sparse.sum()), "input_members_sha256": {k: v[0] for k, v in DATA.items()},
            "holdout_urgent_engines": sum(truth <= URGENT).item(),
            "simulated_inspection_hours": HOUR_CAP, "simulated_max_visits": SLOT_CAP,
            "simulated_part_caps": PART_CAPS, "urgency_cycles": URGENT,
        },
        "models": curves,
        "clusters": cluster_scores,
        "plans": plans,
        "labor_sensitivity": labor_sensitivity,
        "oracle_feasible_urgent_bound": oracle_max,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/cmapss-pinned.zip"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.out)
