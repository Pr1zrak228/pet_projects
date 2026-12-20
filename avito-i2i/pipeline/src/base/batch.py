"""Index the already frozen graph order, and keep label access on a separate path."""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in [HERE / "ct", HERE / "ct/core"]:
    sys.path.insert(0, str(p))
from make_scores import take
from select_policy import score
from transfer import Day, load, predict

P = 132
S = 40
dtype = np.dtype(
    [
        ("n", "<i4"),
        ("ids", "<i4", P),
        ("seq", "<f4", (S, 18)),
        ("item", "<f4", (P, 44)),
        ("pairs", "u1", (P, S, 2)),
    ]
)
assert dtype.itemsize == 37204


def argparser():
    p = argparse.ArgumentParser()
    for key, d in [
        ("cache", "cache/previous/base/graph"),
        ("matched", "cache/previous/base/matched"),
        ("data", "cache/previous/base/features"),
        ("paths", "data"),
        ("models", "models"),
        ("results", "results"),
    ]:
        p.add_argument("--" + key, type=Path, default=Path(d))
    p.add_argument("--threads", type=int, default=3)
    return p


class Batch:
    def __init__(self, d, a):
        self.d, self.a = d, a
        source = a.paths / f"path{d}.bin"
        self.raw = z = np.memmap(source, mode="r", dtype=dtype)
        self.h = z["seq"]
        q = np.fromfile(a.data / f"q{d}.bin", dtype="i4").reshape(-1, 105)
        assert len(q) == len(z)
        self.query = q
        self.v = np.arange(P) < z["n"][:, None]
        self.ids = z["ids"]
        assert np.array_equal(q[:, 5:], self.ids[:, :100])
        assert np.array_equal(self.v[:, :100].sum(1), q[:, 4])
        assert not ((self.ids == q[:, 3, None]) & self.v).any()
        sortedid = np.sort(np.where(self.v, self.ids.astype("int64"), 2**35))
        assert not ((sortedid[:, 1:] == sortedid[:, :-1]) & self.v[:, 1:]).any()
        self.q = np.memmap(a.data / f"features{d}.bin", mode="r", dtype="f4").reshape(len(q), -1)[
            :, :49
        ]

    def targets(self):
        assert self.d
        y = np.fromfile(self.a.paths / f"labels{self.d}.bin", dtype="u1").reshape(-1, P, 4)
        assert not y[~self.v].any() and y.max() == 1
        with np.load(self.a.cache / f"data/scores{self.d}.npz") as z:
            assert np.array_equal(y[:, :100, 0], z["y"]), np.sum(y[:, :100, 0] != z["y"])
            assert (y[:, :, 0].sum(1) <= z["m"][:, 6]).all()
        return y

    def ct(self):
        # Use only the prior phase of CT on the two tuning folds.
        d = self.d
        assert d in (5, 4, 3, 2, 1, 0)
        stage = "pilot" if d in (5, 4) else "final"
        folder = HERE / "ct/models" / stage
        assert min(load(folder / "training.json")["days"]) > d
        a = Day(d, self.a)
        pred = predict(a, folder, self.a, "CT")
        base = score(a.sp, a.v, pred, {"C": 0.75, "T": 0.15}, 0.25)
        # Reorder the new feature rows to CT order only at scoring time.
        src = np.where(self.v[:, :100], self.ids[:, :100].astype("i8"), 2**32)
        dst = np.where(a.v, a.ids.astype("i8"), 2**32)
        p = take(src.argsort(kind="stable"), dst.argsort(kind="stable").argsort(kind="stable"))
        assert (take(src, p) == dst).all()
        perm = np.column_stack([p, np.broadcast_to(np.arange(100, P), (len(p), P - 100))])
        return a, base, pred, perm


if __name__ == "__main__":
    p = argparser()
    a = p.parse_args()
    for d in (7, 6, 5, 4):
        b = Batch(d, a)
        y = b.targets()
        print(d, len(y), int(b.v[:, 100:].sum()), y[:, :100].sum((0, 1)), y[:, 100:].sum((0, 1)))
