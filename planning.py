"""Offline capacity selection over hypothetical civilian inspection cases."""
from collections import Counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

PART_CAPS = {"P-A": 9, "P-B": 8, "P-C": 7}
HOUR_CAP = 56
SLOT_CAP = 24


def summarize(cases, chosen):
    return {
        "inspection_count": len(chosen),
        "inspection_hours": sum(cases[i]["hours"] for i in chosen),
        "parts_used": dict(sorted(Counter(cases[i]["part"] for i in chosen).items())),
        "expected_urgent_cases": round(sum(cases[i]["risk"] for i in chosen), 6),
    }


def choose(cases, hour_cap):
    """Maximize total score, subject to the same capacity used by both baselines."""
    if not cases:
        return []
    matrix = np.array([
        [c["hours"] for c in cases],
        np.ones(len(cases)),
        *([int(c["part"] == p) for c in cases] for p in PART_CAPS),
    ])
    risk = np.array([c["risk"] for c in cases], dtype=float)
    result = milp(
        c=-risk,
        integrality=np.ones(len(cases)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(matrix, 0, [hour_cap, SLOT_CAP, *PART_CAPS.values()]),
    )
    if not result.success:
        raise RuntimeError(result.message)
    return np.flatnonzero(result.x > 0.5).tolist()


def greedy(cases, key, hour_cap):
    chosen = []
    hours = 0
    used = Counter()
    for i in sorted(range(len(cases)), key=lambda i: (-cases[i][key], cases[i]["engine"])):
        case = cases[i]
        part, cost = case["part"], case["hours"]
        if len(chosen) < SLOT_CAP and hours + cost <= hour_cap and used[part] < PART_CAPS[part]:
            chosen.append(i)
            hours += cost
            used[part] += 1
    return chosen


def plan(cases, hour_cap=HOUR_CAP):
    methods = {
        "oldest_first": greedy(cases, "cycles", hour_cap),
        "risk_rank": greedy(cases, "risk", hour_cap),
        "constrained_risk": choose(cases, hour_cap),
    }
    result = {}
    for name, chosen in methods.items():
        summary = summarize(cases, chosen)
        assert summary["inspection_count"] <= SLOT_CAP
        assert summary["inspection_hours"] <= hour_cap
        assert all(n <= PART_CAPS[p] for p, n in summary["parts_used"].items())
        result[name] = {**summary, "engines": [cases[i]["engine"] for i in chosen]}
    return result
