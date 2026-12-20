"""Local checks for pinning, padding and information available to the reranker."""

import argparse
from pathlib import Path

import numpy as np
from blockio import batches
from corrections import VARIANTS, adjustments, old, ordering
from make_scores import FIELDS, K, Snapshot, rank, take


def toy():
    r = np.random.default_rng(932)
    v = np.arange(100)[None, :] < np.array([0, 1, 3, 10, 17, 100])[:, None]
    raw = r.normal(size=(*v.shape, 4))
    ind = rank(old(raw, 1), v)
    s = take(raw, ind)
    x = np.zeros((*v[:, :K].shape, len(FIELDS)), dtype="f4")
    b, a, _ = adjustments(None, s, v, x, 1, 1, "SP")
    assert np.all(ordering(b, a, v, "B") == np.arange(100))
    o = ordering(b, a, v, "S")
    fixed = ordering(b, a, v, "SP")
    for j in range(len(b)):
        assert fixed[j, 0] == 0
        assert np.array_equal(fixed[j, 1:], o[j][o[j] != 0])
    s[~v] = 1.0e6
    nb, na, _ = adjustments(None, s, v, x, 1, 1, "SP")
    assert np.array_equal(ordering(nb, na, v, "SP"), fixed)


def real(root, day):
    # A changed target or total cannot enter the top-100 scores or raw features.
    with (root / f"data/{day}.bin").open("rb") as f:
        meta, h, r = next(batches(f, 61))
    model = Snapshot(root, day, 2)
    first = model.batch(meta, h, r)
    corrupted = r.copy()
    corrupted[:, 1] = 1 - corrupted[:, 1]
    meta2 = [(*m[:5], 997, 0, m[7]) for m in meta]
    second = model.batch(meta2, h, corrupted)
    for k in ["s", "x", "ids", "v"]:
        np.testing.assert_array_equal(first[k], second[k])
    assert not np.array_equal(first["y"], second["y"])
    print(
        "Unchanged scores and tensors after target perturbation on",
        len(meta),
        "queries",
        len(r),
        "rows",
    )


def offline(folder):
    u = np.random.default_rng(422)
    n = 55
    v = np.arange(100)[None, :] < u.integers(0, 101, size=n)[:, None]
    s = u.normal(size=(n, 100, 4))
    s = take(s, rank(old(s, 1), v))
    x = u.random((n, K, len(FIELDS)), dtype="f4")
    b, a, w = adjustments(folder, s, v, x, 1, 2)
    assert np.isfinite(w).all() and np.allclose(w.sum(1), 1.0)
    for key in VARIANTS:
        order = ordering(b, a, v, key)
        assert np.all(np.sort(order, axis=1) == np.arange(100))
        if "P" in key:
            assert (order[:, 0] == 0).all()
    # Query outputs must not depend on weights, other requests or batch position.
    j = 7
    b2, a2, w2 = adjustments(folder, s[j : j + 1], v[j : j + 1], x[j : j + 1], 1, 2)
    np.testing.assert_allclose(w2[0], w[j])
    for key in VARIANTS:
        assert np.array_equal(ordering(b2, a2, v[j : j + 1], key)[0], ordering(b, a, v, key)[j])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path)
    p.add_argument("--folder", type=Path)
    a = p.parse_args()
    toy()
    if a.root:
        real(a.root, 3)
    if a.folder:
        offline(a.folder)
    print("Passed")
