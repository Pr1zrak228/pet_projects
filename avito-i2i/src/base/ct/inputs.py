import argparse
from pathlib import Path

import numpy as np


def make(cache, raw, out, days):
    out.mkdir(exist_ok=True, parents=True)
    markets = np.loadtxt(raw / "markets.tsv", dtype=np.int32, ndmin=2)
    assert np.array_equal(markets[:, 0], np.arange(len(markets)))
    for day in days:
        with np.load(cache / f"data/scores{day}.npz") as z:
            m, v, ids = [z[k] for k in ("m", "v", "ids")]
        assert (m[:, 0] == day).all() and v.shape == ids.shape == (len(m), 100)
        assert not (v[:, 1:] & ~v[:, :-1]).any()
        # Only identifiers and validity, no future targets, local scores or activity counts.
        q = np.column_stack([markets[m[:, 1], 1:], m[:, 3:5], v.sum(1), ids]).astype("<i4")
        q.tofile(out / f"q{day}.bin")
        print(day, len(m), int(v.sum()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["cache", "raw", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("days", nargs="+", type=int)
    a = p.parse_args()
    make(a.cache, a.raw, a.out, a.days)
