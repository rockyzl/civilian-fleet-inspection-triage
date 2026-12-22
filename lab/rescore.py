"""Recompute all scores from saved forecasts and the previously scored outcomes."""

import tempfile
from common import *

FIT = BASE / "forecasts"


def decode(model, p, table, y):
    u = table["unit"]
    stats = summary(p, y, u)
    cum = np.minimum(1, np.cumsum(p, 1))
    pred = p @ MID
    for key, pr in zip(KEYS, cum[:, :7].T):
        table[model + "_p" + str(key)] = pr
    table[model + "_mean"] = pred
    table[model + "_lower"] = START[np.argmax(cum >= 0.1, 1)]
    table[model + "_upper"] = END[np.argmax(cum >= 0.9, 1)]
    st = []
    for l, h in [(0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]:
        ix = (cum[:, 6] >= l) & (cum[:, 6] < h)
        if ix.sum():
            st.append(
                [
                    l,
                    min(h, 1),
                    int(ix.sum()),
                    float(cum[ix, 6].mean()),
                    float((y[ix] <= 30).mean()),
                ]
            )
    stats["row_calibration"] = st
    return stats


def evaluate(out, truth):
    scores = {}
    frames = {}
    for t in ["training", "validation", "test80", "official", "oof"]:
        if t == "oof":
            parts = [np.load(FIT / (k + ".npz")) for k in FLEETS]
            g = {key: np.concatenate([a[key] for a in parts]) for key in parts[0].files}
        else:
            g = dict(np.load(FIT / (t + ".npz")))
        u = g["unit"]
        y = g.get("truth", truth)
        tb = {"unit": u, "cycle": g["cycle"], "actual": y}
        st = {
            "engines": len(np.unique(u)),
            "observations": len(u),
            "urgent": int(sum(y <= 30)),
            "models": {},
        }
        for m in ["distRF", "cnn", "scrambled", "CNN3", "CNN5"]:
            if m in g:
                st["models"][m] = decode(m, g[m], tb, y)
        for m in ["age", "HGB", "RF", "XGB"]:
            if m + "_life" in g:
                mn = tb[m + "_mean"] = g[m + "_life"].astype(float)
                pr = tb[m + "_p30"] = g[m + "_risk"].astype(float)
                st["models"][m] = {
                    "mae": float(group_avg(abs(mn - y), u)),
                    "brier": {"30": float(group_avg((pr - (y <= 30)) ** 2, u))},
                }
        scores[t] = st
        frames[t] = pd.DataFrame(tb)
    assert len(set(frames["training"].unit) & set(frames["validation"].unit)) == 0
    for t, tab in frames.items():
        tab.to_csv(out / (t + ".csv"), index=False, float_format="%.9g")
    dump(out / "scores.json", scores)
    dump(
        out / "machine_examples.json",
        json.loads(frames["official"].to_json(orient="records")),
    )
    print("verified aligned predictions", flush=True)


if __name__ == "__main__":
    verify(FIT)
    verify(BASE / "results")
    official = pd.read_csv(BASE / "results" / "official.csv")
    assert np.array_equal(official.unit, np.arange(1, 101))
    with tempfile.TemporaryDirectory() as t:
        target = Path(t)
        evaluate(target, official.actual.to_numpy())
        for f in target.iterdir():
            assert sha(f) == sha(BASE / "results" / f.name), f.name
        print("Five tables and all aggregate scores match the saved evaluation.")
