"""Single-action counterfactual on complete simulated trajectories. All dollars synthetic."""

from common import *
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix
from collections import Counter

STEPS = (0, 10, 20)
POLICIES = ("none", "fixed_count", "rolling_count", "fixed_cost", "rolling_cost")
BUDGET = {0: 9, 10: 9, 20: 10}
LIMITS = {"A": {"P-A": 5, "P-B": 4, "P-C": 3}, "B": {"P-A": 4, "P-B": 4, "P-C": 4}}


def columns():
    raw = json.loads((BASE / "resources.json").read_text())
    assert list(map(int, sorted(raw, key=int))) == list(range(1, 101))
    assert all(set(r) == {"hours", "part"} for r in raw.values())
    return {int(i): r for i, r in raw.items()}


def assets(seed):
    values = np.random.default_rng(seed).permutation(
        [20000] * 50 + [60000] * 30 + [180000] * 20
    )
    return {
        i: {**r, "loss": int(values[i - 1]), "preventive": 2000 + 200 * r["hours"]}
        for i, r in columns().items()
    }


def optimize(probs, board, stock, work, cost):
    # Each candidate contains only probabilities that were available on this board.
    times = [t for t in STEPS if t >= board]
    options = []
    for i in sorted(probs):
        for t in times:
            c = probs[i]
            risk = c[30 - board] - c[t - board]
            score = (
                work[i]["loss"] * risk - work[i]["preventive"] * (1 - c[t - board])
                if cost
                else risk
            )
            if score > 1e-10 and stock[work[i]["part"]] > 0:
                options.append((i, t, score))
    if not options:
        return {}
    rows = []
    caps = []
    for i in sorted(probs):
        rows.append([int(j == i) for j, t, s in options])
        caps.append(1)
    for t in times:
        rows.append([work[j]["hours"] * int(tt == t) for j, tt, s in options])
        caps.append(BUDGET[t])
        rows.append([int(tt == t) for j, tt, s in options])
        caps.append(4)
    for p, limit in stock.items():
        rows.append([int(work[j]["part"] == p) for j, t, s in options])
        caps.append(limit)
    # Normalize cost units, then use a negligible tie preference for early slots and lower IDs.
    score = np.array(
        [
            s / (10000 if cost else 1) + 1e-8 * (31 - t) * (201 - j) / 6400
            for j, t, s in options
        ]
    )
    r = milp(
        c=-score,
        integrality=np.ones(len(score)),
        bounds=Bounds(0, 1),
        constraints=LinearConstraint(csc_matrix(rows), 0, caps),
        options={"mip_rel_gap": 0.0, "time_limit": 12.0},
    )
    assert r.success and np.max(np.abs(r.x - np.round(r.x))) < 1.0e-5, r.message
    chosen = np.flatnonzero(r.x > 0.5)
    assert (np.asarray(rows)[:, chosen].sum(1) <= np.asarray(caps)).all()
    return {options[q][0]: options[q][1] for q in chosen}


def forecasts(table, model):
    assert set(table["unit"]) <= set(PARTITION)
    cdf = np.cumsum(table[model], 1).clip(0, 1)
    return {
        (int(u), int(a)): {0: 0.0, **dict(zip(KEYS, map(float, c[:7])))}
        for u, a, c in zip(table["unit"], table["cycle"], cdf)
    }


def simulate(key, board_data, end, work, age, policy):
    # A controller reveals only current survivors to the planner, then retires executed orders.
    stock = LIMITS[key].copy()
    base = {i for i in FLEETS[key].tolist() if end[i] > age}
    completed = {}
    plan = {}
    rounds = []
    expired = 0
    for t in STEPS:
        live = sorted(i for i in base if i not in completed and end[i] > age + t)
        probs = {i: board_data[i, age + t] for i in live}
        if policy != "none" and (t == 0 or policy.startswith("rolling")):
            plan = optimize(probs, t, stock, work, policy.endswith("cost"))
        expired += sum(time == t and i not in live for i, time in plan.items())
        acted = [i for i in live if plan.get(i) == t]
        assert len(acted) <= 4 and sum(work[i]["hours"] for i in acted) <= BUDGET[t]
        for i in acted:
            assert i not in completed
            completed[i] = t
            stock[work[i]["part"]] -= 1
        assert min(stock.values()) >= 0
        rounds.append(
            {
                "board": t,
                "plan": {i: v for i, v in plan.items() if v >= t and i in live},
                "jobs": acted,
                "remaining": stock.copy(),
            }
        )
    due = {i for i in base if end[i] <= age + 30}
    missed = due - set(completed)
    hours = sum(work[i]["hours"] for i in completed)
    cost = sum(work[i]["preventive"] for i in completed)
    loss = sum(work[i]["loss"] for i in missed)
    assert all(end[i] > age + t for i, t in completed.items()) and hours <= 28
    return (
        dict(
            n=len(base),
            due=len(due),
            jobs=len(completed),
            hours=hours,
            caught=len(due) - len(missed),
            missed=len(missed),
            expired=expired,
            preventive=cost,
            loss=loss,
            total=cost + loss,
        ),
        completed,
        rounds,
    )


def replay(fit, out):
    verify(fit)
    boards = {}
    terminal = {}
    rows = []
    tracks = {}
    for key in FLEETS:
        t = np.load(fit / (key + ".npz"))
        assert set(t["unit"]) == set(FLEETS[key])
        for i, a, r in zip(t["unit"], t["cycle"], t["truth"]):
            assert terminal.setdefault(int(i), int(a + r)) == int(a + r)
        for model in ["distRF", "cnn"]:
            boards[key, model] = forecasts(t, model)

    def run(model, age, seed, policy, detail=False):
        jobs = assets(seed)
        totals = Counter()
        actions = {}
        logs = {}
        for key in FLEETS:
            s, completed, steps = simulate(
                key, boards[key, model], terminal, jobs, age, policy
            )
            totals.update(s)
            actions.update(completed)
            logs[key] = steps
        assert (
            totals["caught"] + totals["missed"] == totals["due"]
            and totals["hours"] <= 56
        )
        rec = dict(model=model, age=age, seed=seed, policy=policy, **totals)
        rows.append(rec)
        if detail:
            tracks[policy] = dict(actions=actions, rounds=logs)
        return rec

    for model in ["distRF", "cnn"]:
        for age in [150, 120, 180]:
            for pol in POLICIES:
                run(model, age, 101, pol, model == "distRF" and age == 150)
        print("completed", model, flush=True)
    for seed in range(102, 122):
        for pol in ["rolling_count", "rolling_cost"]:
            run("distRF", 150, seed, pol)
        if seed % 5 == 0:
            print("loss assignments through", seed, flush=True)
    rep = []
    for key, group in FLEETS.items():
        work = assets(101)
        for i in sorted(group.tolist()):
            if terminal[i] <= 150:
                continue
            path = {
                t: boards[key, "distRF"][i, 150 + t]
                for t in STEPS
                if terminal[i] > 150 + t
            }
            rep.append(
                dict(
                    id=i,
                    group=key,
                    remaining=terminal[i] - 150,
                    risks=path,
                    **work[i],
                    actions={p: tracks[p]["actions"].get(i) for p in POLICIES},
                )
            )
    dump(out / "plans.json", dict(summary=rows, boards=tracks, machines=rep))
    pd.DataFrame(rows).to_csv(out / "costs.csv", index=False)
    print("replay complete", len(rows), flush=True)
