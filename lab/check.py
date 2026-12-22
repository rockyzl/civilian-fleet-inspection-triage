"""Read-only audit of existing results. Does not load model weights or raw labels."""

from common import *
from planner import assets, STEPS, LIMITS, BUDGET

fit = BASE / "forecasts"
out = BASE / "results"
verify(fit)
verify(out)
s = json.loads((out / "scores.json").read_text())
p = json.loads((out / "plans.json").read_text())
sel = json.loads((fit / "official_choice.json").read_text())
assert set(sel["inner_train"]).isdisjoint(sel["validation"]) and sel["chosen"] == 5
assert set(sel["inner_train"]) | set(sel["validation"]) == set(range(1, 101))
for k, sz in [
    ("training", 854),
    ("validation", 252),
    ("test80", 100),
    ("official", 100),
    ("oof", 1106),
]:
    df = pd.read_csv(out / (k + ".csv"))
    assert len(df) == sz and not df.duplicated(["unit", "cycle"]).any()
    for m, values in s[k]["models"].items():

        def avg(z):
            return z.groupby(df.unit).mean().mean()

        assert np.isclose(avg(abs(df[m + "_mean"] - df.actual)), values["mae"])
        assert np.isclose(
            avg((df[m + "_p30"] - (df.actual <= 30)) ** 2), values["brier"]["30"]
        )
        if "mean_brier" not in values:
            continue
        err = []
        for j in KEYS:
            v = avg((df[m + "_p" + str(j)] - (df.actual <= j)) ** 2)
            assert np.isclose(v, values["brier"][str(j)])
            if j != 2:
                err.append(v)
        assert np.isclose(np.mean(err), values["mean_brier"])
        assert (
            np.diff(df[[m + "_p" + str(j) for j in KEYS]].values, axis=1) >= -1e-10
        ).all()
        assert np.isclose(
            avg((df.actual >= df[m + "_lower"]) & (df.actual <= df[m + "_upper"])),
            values["coverage"],
        )
print(
    "5 score tables, train/validation separation, cumulative risks and interval coverage passed"
)
sc = pd.DataFrame(p["summary"])
assert (
    len(sc) == 70
    and (sc.caught + sc.missed == sc.due).all()
    and (sc.preventive + sc.loss == sc.total).all()
)
assert (sc.hours <= 56).all() and (sc.jobs <= 24).all()
units = {m["id"]: m for m in p["machines"]}
assert len(units) == 93
for pol, q in p["boards"].items():
    row = sc[
        (sc.model == "distRF") & (sc.age == 150) & (sc.seed == 101) & (sc.policy == pol)
    ].iloc[0]
    seen = {}
    for group in FLEETS:
        stock = LIMITS[group].copy()
        for r in q["rounds"][group]:
            assert len(r["jobs"]) <= 4
            assert sum(units[n]["hours"] for n in r["jobs"]) <= BUDGET[r["board"]]
            for n in r["jobs"]:
                u = units[n]
                assert (
                    n not in seen
                    and u["group"] == group
                    and u["remaining"] > r["board"]
                )
                seen[n] = r["board"]
                stock[u["part"]] -= 1
            assert stock == r["remaining"] and min(stock.values()) >= 0
    assert seen == {int(k): v for k, v in q["actions"].items()}
    assert row.caught == sum(units[n]["remaining"] <= 30 for n in seen)
    assert row.jobs == len(seen) and row.hours == sum(units[n]["hours"] for n in seen)
    assert row.preventive == sum(units[n]["preventive"] for n in seen)
    assert row.loss == sum(
        a["loss"] for i, a in units.items() if i not in seen and a["remaining"] <= 30
    )
print(
    "Verified all five primary policies by individual job, time and part, and all 70 scenario totals"
)
r = sc[sc.seed > 101].pivot(index="seed", columns="policy", values="total")
d = r.rolling_count - r.rolling_cost
assert (d > 0).sum() == 19 and d.median() == 232600 and min(d) == -37600
print("20 alternative cost assignments on the same fleet checked")
