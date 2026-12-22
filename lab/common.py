"""Shared definitions for the civilian FD001 replay."""

import hashlib, io, json, os, platform, resource, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("FD001_ZIP", BASE.parent / "data/cmapss-pinned.zip"))
EXPECTED = {
    "train": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
END = np.r_[2, np.arange(5, 401, 5)]
START = np.r_[1, END[:-1] + 1]
MID = (START + END) / 2
KEYS = [2, 5, 10, 15, 20, 25, 30]
COLS = [f"s{v}" for v in [2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21]]
PARTITION = np.random.default_rng(417).permutation(np.arange(1, 101))
FLEETS = {"A": PARTITION[:50], "B": PARTITION[50:]}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    with Path(path).open("x") as f:
        json.dump(
            obj,
            f,
            indent=2,
            sort_keys=True,
            allow_nan=False,
            default=lambda v: v.tolist(),
        )
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())


def read_member(k):
    with zipfile.ZipFile(DATA) as z:
        names = [n for n in z.namelist() if Path(n).name == k + "_FD001.txt"]
        assert len(names) == 1
        b = z.read(names[0])
    assert hashlib.sha256(b).hexdigest() == EXPECTED[k]
    t = pd.read_csv(io.BytesIO(b), sep=r"\s+", header=None)
    assert t.notna().all().all()
    if k == "RUL":
        assert t.shape == (100, 1)
        return t[0].to_numpy()
    t.columns = ["unit", "cycle", "u1", "u2", "u3"] + [f"s{i}" for i in range(1, 22)]
    assert np.all(t.unit.unique() == np.arange(1, 101))
    assert np.all(t.cycle == t.groupby("unit").cumcount() + 1)
    return t


def memory():
    n = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert n < 3072 and shutil.disk_usage(BASE).free > 2**30
    return round(n, 2)


def group_avg(x, u):
    ids = np.unique(u)
    return np.mean([x[u == i].mean(axis=0) for i in ids], axis=0)


def summary(p, y, u):
    assert len(y) == len(u) == len(p) and (y > 0).all() and (y <= 400).all()
    assert (
        np.isfinite(p).all() and np.min(p) >= 0 and np.allclose(p.sum(1), 1, atol=2e-6)
    )
    c = np.minimum(1.0, np.cumsum(p.astype(float), 1))
    low = START[np.argmax(c >= 0.10, 1)]
    high = END[np.argmax(c >= 0.90, 1)]
    stats = group_avg((c[:, :7] - (y[:, None] <= END[:7])) ** 2, u)
    return dict(
        engines=len(np.unique(u)),
        rows=len(y),
        mean_brier=float(stats[1:].mean()),
        brier={str(int(k)): float(s) for k, s in zip(KEYS, stats)},
        mae=float(group_avg(abs(p @ MID - y), u)),
        coverage=float(group_avg((low <= y) & (y <= high), u)),
        width=float(group_avg(high - low + 1, u)),
    )


def inventory(path):
    return {
        f.name: sha(f)
        for f in sorted(path.glob("*"))
        if f.is_file() and f.name != "hashes.json"
    }


def verify(path):
    assert inventory(path) == json.loads((path / "hashes.json").read_text())
