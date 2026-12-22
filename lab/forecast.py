"""CPU-only forecasts. No reader call for official answers. Run from this directory."""

from common import *
import torch
from torch import nn
from sklearn.ensemble import RandomForestRegressor
import argparse, importlib.metadata as md

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
sys.path.insert(0, str(BASE.parent))
from benchmark import features, regressor, classifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBRegressor, XGBClassifier

EPOCHS = 16


class Windows:
    def __init__(self, df, official=False):
        self.df = df
        # Form the window at an observation by indexing back within the unit.
        idx = df.index[df.cycle.ge(12)].to_numpy()
        if official:
            idx = df.groupby("unit").tail(1).index.to_numpy()
        self.id = df.unit.values[idx]
        self.age = df.cycle.values[idx]
        ii = idx[:, None] + np.arange(-11, 1)
        assert np.all(df.unit.values[ii] == self.id[:, None])
        self.x = df[COLS].values[ii].astype("float32")
        self.tab = np.c_[self.age, self.x.mean(1), self.x[:, -1] - self.x[:, 0]]
        self.legacy = features(df, COLS).drop(columns="unit").iloc[idx].to_numpy()
        self.row = idx
        self.official = official
        if not official:
            self.y = (df.groupby("unit").cycle.transform("max") - df.cycle).to_numpy()[
                idx
            ]
        # Stable permutations per window with a target-independent key.
        state = (
            self.id.astype(np.uint64) * 100003
            + self.age.astype(np.uint64)
            + int(official) * 20000000
            + 731
        )
        key = state[:, None] * np.uint64(101) + np.arange(12, dtype=np.uint64)
        key ^= key >> np.uint64(16)
        key *= np.uint64(0x45D9F3B)
        key ^= key >> np.uint64(16)
        key *= np.uint64(0x45D9F3B)
        key ^= key >> np.uint64(16)
        self.shuffle = np.argsort(key, axis=1)

    def rows(self, ids, fit):
        return np.flatnonzero(
            np.isin(self.id, ids)
            & (self.y > 0)
            & (
                (self.age % 5 == 0)
                if fit
                else ((self.age % 10 == 0) & (self.age >= 100))
            )
        )

    def one(self, indices, center, scale, scramble):
        x = (self.x[indices] - center) / scale
        if scramble:
            x = np.take_along_axis(x, self.shuffle[indices, :, None], axis=1)
        a = (self.age[indices] / 200.0).astype("float32")[:, None]
        assert np.isfinite(x).all()
        return torch.tensor(x.transpose(0, 2, 1).copy()), torch.tensor(a)


class TimeNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(15, 24, k), nn.ReLU(), nn.Conv1d(24, 24, 3), nn.ReLU()
        )
        self.head = nn.Sequential(nn.Linear(25, 48), nn.ReLU(), nn.Linear(48, len(END)))

    def forward(self, x, age):
        return self.head(torch.cat([self.layers(x).mean(-1), age], 1))


def tensor_finite(t):
    if not torch.isfinite(t).all():
        raise ValueError("nonfinite training tensor")


def safeprob(p):
    assert (
        np.isfinite(p).all() and (p >= 0).all() and np.allclose(p.sum(1), 1, atol=2e-6)
    )
    return p / p.sum(1, keepdims=True)


def bins(y):
    assert min(y) > 0 and max(y) <= END[-1]
    return np.searchsorted(END, y)


def event(kind, **payload):
    item = dict(
        run=run_key,
        idx=len(history),
        at=time.time(),
        elapsed=round(time.monotonic() - clock, 3),
        peak_mib=memory(),
        kind=kind,
        **payload,
    )
    history.append(item)
    with (dest / "events.jsonl").open("a") as f:
        f.write(json.dumps(item, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    print(json.dumps(item), flush=True)
    if item["elapsed"] > 410:
        raise TimeoutError()


def claim(key):
    assert key in planned and key not in done
    event("fit", key=key)


def finish(key):
    assert key in planned and key not in done
    done.add(key)
    event("finished", key=key, completed=len(done), total=len(planned))


def network(key, rows, k, shuffle, valid=None):
    claim(key)
    torch.manual_seed(17)
    center = train.x[rows].mean(axis=(0, 1), dtype=np.float64).astype("float32")
    scale = train.x[rows].std(axis=(0, 1), dtype=np.float64).astype("float32")
    assert (scale > 0).all() and np.isfinite(scale).all()
    net = TimeNet(k)
    x, a = train.one(rows, center, scale, shuffle)
    y = torch.tensor(bins(train.y[rows]))
    cum = (y[:, None] <= torch.arange(len(END))).float()
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.01)

    def infer(data, ix):
        net.eval()
        with torch.no_grad():
            scores = net(*data.one(ix, center, scale, shuffle))
            return safeprob(scores.softmax(1).double().numpy())

    last = None
    for ep in range(2 if smoke else EPOCHS):
        net.train()
        loss0 = 0.0
        for i in torch.randperm(len(y)).split(256):
            opt.zero_grad(set_to_none=True)
            z = net(x[i], a[i])
            loss = (
                nn.functional.cross_entropy(z, y[i])
                + 0.1 * ((z.softmax(1).cumsum(1) - cum[i]) ** 2).sum(1).mean()
            )
            tensor_finite(loss)
            loss.backward()
            for p in net.parameters():
                tensor_finite(p.grad)
            opt.step()
            for p in net.parameters():
                tensor_finite(p)
            loss0 += loss.item() * len(i)
        val = None
        if valid is not None:
            val = summary(infer(train, valid), train.y[valid], train.id[valid])[
                "mean_brier"
            ]
        event(
            "epoch",
            key=key,
            epoch=ep + 1,
            loss=loss0 / len(y),
            inner_brier=val,
            increased=bool(last is not None and val > last),
        )
        last = val
    saved = dest / (key + ".pt")
    torch.save(
        {
            "weights": net.state_dict(),
            "k": k,
            "scramble": shuffle,
            "center": torch.tensor(center),
            "scale": torch.tensor(scale),
        },
        saved,
    )
    model = torch.load(saved, map_location="cpu", weights_only=True)
    assert all(
        torch.equal(v, model["weights"][name]) for name, v in net.state_dict().items()
    )
    finish(key)
    return infer


def forest(key, rows):
    claim(key)
    x, y = train.tab[rows], train.y[rows]
    rf = RandomForestRegressor(
        n_estimators=160,
        min_samples_leaf=6,
        max_features=0.8,
        random_state=17,
        n_jobs=2,
    ).fit(x, y)
    leaves = rf.apply(x).T
    distributions = []
    for leaf in leaves:
        arr = np.zeros((leaf.max() + 1, len(END)), dtype=float)
        np.add.at(arr, (leaf, bins(y)), 1.0)
        distributions.append(arr / np.maximum(1.0, arr.sum(1, keepdims=True)))

    def infer(data, ix):
        idx = rf.apply(data.tab[ix]).T
        return safeprob(
            sum(arr[leaf] for arr, leaf in zip(distributions, idx)) / len(idx)
        )

    finish(key)
    return infer


def legacy(prefix, ids, outputs):
    df = train.df
    t = features(df, COLS).drop(columns="unit").to_numpy()
    y = df.groupby("unit").cycle.transform("max") - df.cycle
    ok = df.unit.isin(ids) & ((df.cycle % 5 == 0) | (y == 0))
    f = dict(
        n_estimators=300,
        min_samples_leaf=3,
        max_features=0.8,
        n_jobs=2,
        random_state=17,
    )
    g = dict(
        max_depth=4,
        learning_rate=0.1,
        min_child_weight=5,
        reg_lambda=1.0,
        tree_method="hist",
        device="cpu",
        n_jobs=2,
        random_state=17,
    )
    for m in ["age", "HGB", "RF", "XGB"]:

        def pick(x):
            return x[:, :1] if m == "age" else x

        x = pick(t[ok])
        target = y[ok]
        for what in ["life", "risk"]:
            key = prefix + "_" + m + "_" + what
            claim(key)
            if m in ("age", "HGB"):
                mod = (regressor if what == "life" else classifier)(x, target)
            elif m == "RF":
                mod = (
                    RandomForestRegressor(**f).fit(x, target)
                    if what == "life"
                    else RandomForestClassifier(**f).fit(x, target <= 30)
                )
            else:
                mod = (
                    XGBRegressor(
                        n_estimators=180, objective="reg:squarederror", **g
                    ).fit(x, target)
                    if what == "life"
                    else XGBClassifier(
                        n_estimators=140, objective="binary:logistic", **g
                    ).fit(x, (target <= 30).astype(int))
                )
            for table, ww, ii in outputs:
                xx = pick(ww.legacy[ii])
                table[m + "_" + what] = (
                    mod.predict(xx).clip(min=0)
                    if what == "life"
                    else mod.predict_proba(xx)[:, 1]
                )
                assert np.isfinite(table[m + "_" + what]).all()
            finish(key)


def save_chunk(key, ww, ix, models):
    d = dict(unit=ww.id[ix], cycle=ww.age[ix])
    if not ww.official:
        d["truth"] = ww.y[ix]
    for name, fn in models.items():
        d[name] = fn(ww, ix)
    return d


def keylist(tag):
    keys = ["select3", "select5", "cnn", "scrambled", "distRF"]
    if tag == "official":
        keys += ["inner_scrambled", "inner_distRF"]
        keys += [
            s + "_" + m + "_" + o
            for s in ("old80", "old100")
            for m in ("age", "HGB", "RF", "XGB")
            for o in ("life", "risk")
        ]
    return [tag + "_" + k for k in keys]


def run_one(tag, ids, evaluation):
    sub, va = np.split(ids, [4 * len(ids) // 5])
    assert not set(va) & set(sub)
    if evaluation is not None:
        assert not set(ids) & set(evaluation)
    a, b = train.rows(sub, True), train.rows(va, False)
    key = lambda n: tag + "_" + n
    widths = {}
    nets = {}
    for k in [3, 5]:
        fn = network(key("select" + str(k)), a, k, False, b)
        widths[k] = summary(fn(train, b), train.y[b], train.id[b])
        nets["CNN" + str(k)] = fn
    chosen = min(widths, key=lambda k: (widths[k]["mean_brier"], k))
    selection = {
        "fit": ids,
        "inner_train": sub,
        "validation": va,
        "heldout": evaluation,
        "chosen": chosen,
        "inner_scores": widths,
        "rows": {"inner": len(a), "valid": len(b)},
    }
    dump(dest / (tag + "_choice.json"), selection)
    event(
        "choice",
        group=tag,
        width=chosen,
        choice_hash=sha(dest / (tag + "_choice.json")),
    )
    if tag == "official":
        ii = np.arange(len(test.id))
        nets["scrambled"] = network(key("inner_scrambled"), a, chosen, True, b)
        nets["distRF"] = forest(key("inner_distRF"), a)
        outputs = []
        for name, w, idx in [
            ("training", train, train.rows(sub, False)),
            ("validation", train, b),
            ("test80", test, ii),
        ]:
            outputs.append((save_chunk(name, w, idx, nets), w, idx))
        legacy("official_old80", sub, outputs)
        for name, (tb, _, _) in zip(["training", "validation", "test80"], outputs):
            np.savez_compressed(dest / (name + ".npz"), **tb)
    full = train.rows(ids, True)
    models = {
        "cnn": network(key("cnn"), full, chosen, False),
        "scrambled": network(key("scrambled"), full, chosen, True),
        "distRF": forest(key("distRF"), full),
    }
    if tag == "official":
        out = save_chunk(tag, test, ii, models)
        legacy("official_old100", ids, [(out, test, ii)])
    else:
        out = save_chunk(tag, train, train.rows(evaluation, False), models)
    np.savez_compressed(dest / (tag + ".npz"), **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    smoke = args.smoke
    dest = args.dest
    clock = time.monotonic()
    history = []
    done = set()
    spec = (
        [("official", PARTITION, None)]
        if smoke
        else [
            ("A", FLEETS["B"], FLEETS["A"]),
            ("B", FLEETS["A"], FLEETS["B"]),
            ("official", PARTITION, None),
        ]
    )
    planned = [k for tag, _, _ in spec for k in keylist(tag)]
    meta = {
        "protocol": {
            f: sha(BASE / f)
            for f in [
                "README.md",
                "requirements-fit.txt",
                "common.py",
                "forecast.py",
                "requirements.txt",
            ]
        },
        "parent_benchmark": sha(BASE.parent / "benchmark.py"),
        "input_members": {k: EXPECTED[k] for k in ("train", "test")},
        "machine": platform.platform(),
        "cpu": platform.machine(),
        "threads": 2,
        "partition": PARTITION,
        "args": sys.argv,
        "planned": planned,
        "smoke": smoke,
        "label_reads": 0,
        "scientific_result": False,
        "publication_ready": False,
        "versions": {
            x: md.version(x)
            for x in [
                "numpy",
                "scipy",
                "pandas",
                "torch",
                "scikit-learn",
                "xgboost-cpu",
            ]
        },
    }
    dest.mkdir()
    try:
        dump(dest / "start.json", meta)
        run_key = sha(dest / "start.json")
        event("start")
        train = Windows(read_member("train"))
        test = (
            Windows(read_member("test"), True)
            if not smoke
            else Windows(
                read_member("train").groupby("unit").head(100).reset_index(drop=True),
                True,
            )
        )
        for tag, ids, ev in spec:
            run_one(tag, ids, ev)
        assert len(planned) == len(done) and set(planned) == done
        event("success", fits=len(done), official_label_reads=0)
        dump(dest / "hashes.json", inventory(dest))
    except BaseException as err:
        dump(
            dest / "failed.json",
            {"why": repr(err), "done": sorted(done), "scientific_result": False},
        )
        raise
