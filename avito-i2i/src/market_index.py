"""Read per-category memory maps and group queries by region before exact search."""

from collections import defaultdict
from pathlib import Path

from pipeline_config import log, options, pick

from batch import Batch

import numpy as np

# Keep this dtype aligned with Record in market.cpp. Each row uses 60 bytes.
rec = np.dtype([("r", "<i4"), ("i", "<i4"), ("l", "<i4"), ("x", "<u2", 24)])


def folders(p):
    p.add_argument("--filters", type=Path, default=Path("cache/previous/filters"))
    return p


class Markets:
    def __init__(self, a, d):
        self.b = Batch(d, a)
        self.q = q = self.b.query
        self.d = d
        self.a = a
        self.root = a.features / f"snapshot{d}"
        self.groups = defaultdict(lambda: defaultdict(list))
        for i, (c, r) in enumerate(q[:, :2]):
            self.groups[c][r].append(i)
        old = np.fromfile(a.filters / f"contact{d}.bin", dtype="i4").reshape(-1, 2)
        old = old[np.isin(old[:, 0], np.unique(q[:, 2]), kind="sort")]
        self.forbid = defaultdict(set)
        for u, i in old:
            self.forbid[u].add(i)
        self.history = [{} for _ in q]
        self.aloc = np.full(len(q), 2**32, "i8")

    def each(self):
        for c in sorted(self.groups):
            group = self.groups[c]
            f = np.memmap(self.root / f"items{c}.bin", dtype=rec, mode="r")
            h = np.fromfile(self.root / f"touch{c}.bin", dtype="i4").reshape(-1, 6)
            for i, item, n, fav, age, first in h:
                self.history[i][item] = (n, fav, age, first)
            for r in sorted(group):
                ii = np.array(group[r])
                start = f["r"].searchsorted(r)
                end = f["r"].searchsorted(r, "right")
                part = f[start:end]
                ids = part["i"].copy()
                assert len(ids) > 0 and np.all(ids[1:] > ids[:-1])
                anc = self.q[ii, 3]
                j = np.minimum(np.searchsorted(ids, anc), len(ids) - 1)
                same = ids[j] == anc
                self.aloc[ii[same]] = part["l"][j[same]]
                yield ii, part, ids

    def illegal(self, j):
        uid = self.q[j, 2]
        return self.forbid.get(uid, set())

    def read_labels(self):
        assert self.d > 0
        y = [set() for _ in self.q]
        for c in sorted(self.groups):
            for i, item in np.fromfile(self.root / f"goals{c}.bin", "i4").reshape(-1, 2):
                if item != self.q[i, 3] and item not in self.illegal(i):
                    y[i].add(item)
        with np.load(self.a.cache / f"data/scores{self.d}.npz") as z:
            m = z["m"]
            assert np.array_equal([len(x) for x in y], m[:, 5])
        return y, m[:, 6]


def exactpos(ids, items):
    z = ids.searchsorted(items)
    ok = (z < len(ids)) & (ids[z.clip(max=len(ids) - 1)] == items)
    return z, ok


def prepare_samples(a, d):
    s = Markets(a, d)
    y, known = s.read_labels()
    rng = np.random.default_rng(2261 + d)
    chunks = []
    for ii, part, ids in s.each():
        examples = []
        positives = []
        for i in ii:
            p, ok = exactpos(ids, sorted(y[i]))
            good = p[ok]
            assert len(good) == known[i], (d, i, len(good), known[i])
            positives.extend(good)
            examples.extend((i, j) for j in good)
        if not examples:
            continue
        q, pos = np.array(examples).T
        # Noise from the eligible market, in-batch contacts in this market and graph candidates.
        unif = rng.integers(len(ids), size=(len(q), 44))
        inbatch = rng.choice(positives, size=(len(q), 8))
        rows = s.b.ids[q]
        valid = s.b.v[q]
        col = np.minimum((rng.random((len(q), 12)) * valid.sum(1)[:, None]).astype(int), 131)
        hard, good = exactpos(ids, pick(rows, col))
        hard = np.where(good, hard, unif[:, :12])
        ind = np.column_stack([pos, unif, inbatch, hard])
        keep = np.ones(ind.shape, bool)
        for k, i in enumerate(q):
            denied = y[i] | s.illegal(i) | {s.q[i, 3]}
            keep[k, 1:] = ~np.isin(ids[ind[k, 1:]], list(denied))
        chunks.append((q, part["x"][ind], part["l"][ind] == s.aloc[q, None], keep))
    q, x, loc, mask = [np.concatenate(t) for t in zip(*chunks)]
    assert mask[:, 0].all() and len(q) == int(known.sum())
    np.savez(a.features / f"samples{d}.npz", q=q, x=x, loc=loc, mask=mask)
    log("training examples", d, len(q), int(mask[:, 1:].sum()))


if __name__ == "__main__":
    a = folders(options()).parse_args()
    for d in (7, 6, 5, 4):
        prepare_samples(a, d)
