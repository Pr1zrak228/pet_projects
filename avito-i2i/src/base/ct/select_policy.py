"""Pick one policy on -5, -4. The search cannot read any -3 through -1 targets."""

from itertools import combinations, product

import numpy as np
from make_scores import take
from transfer import Day, checksum, dump, load, parser, predict, say

D = 1 / np.log2(np.arange(2, 12))
IDEAL_DCG = np.r_[0, D.cumsum()]
CODES = ["".join(z) for k in (1, 2, 3) for z in combinations("CMT", k)]


def score(sp, v, pred, weights, margin):
    base = np.where(v, sp, -np.inf)
    # Without a correction, all these policies exactly reproduce SP.
    if margin == "pin":
        base[:, 0] = np.inf
    else:
        base[:, 0] = base.max(1) + margin
    for k, w in weights.items():
        if w:
            base += w * pred[k]
    return base


def sort(a, pred, weights, margin):
    base = score(a.sp, a.v, pred, weights, margin)
    ix = np.argsort(-base, axis=1, kind="stable")
    assert np.array_equal(take(a.v, ix), a.v)
    assert (np.sort(ix) == np.arange(100)).all()
    return ix


def perf(a, pred):
    # For speed, find ranks only at positives. Zero-hit groups still count.
    r, c = np.nonzero(a.y)
    denom = IDEAL_DCG[np.minimum(10, a.m[r, 5])]
    discount = np.r_[D, np.zeros(90)]

    def gain(weights, margin):
        z = score(a.sp, a.v, pred, weights, margin)
        t = z[r, c, None]
        rows = z[r]
        rank = (rows > t).sum(1) + ((rows == t) & (np.arange(100) < c[:, None])).sum(1)
        return float((discount[rank] / denom).sum() / len(a.m))

    return gain


def search(args):
    grid = [
        dict(
            weights=dict(zip("CMT", w)),
            margin=p,
            arm="".join(k for k, s in zip("CMT", w) if s),
            ndcg={},
        )
        for p in ["pin", 0.25, 0.0]
        for w in product(
            [0.0, 0.25, 0.5, 0.75, 1.0, 1.25], [0.0, 0.15, 0.35, 0.6], [0.0, 0.15, 0.35, 0.6]
        )
        if any(w)
    ]
    folder = args.models / "pilot"
    assert load(folder / "training.json")["days"] == [7, 6]
    results = args.results
    results.mkdir(exist_ok=True, parents=True)
    sp = {}
    n = {}
    for d in (5, 4):
        a = Day(d, args, True)
        pred = predict(a, folder, args)
        fn = perf(a, pred)
        sp[str(d)] = fn({}, "pin")
        assert np.isclose(
            sp[str(d)],
            ((take(a.y, a.orig[:, :10]) * D).sum(1) / IDEAL_DCG[np.minimum(10, a.m[:, 5])]).mean(),
        )
        n[str(d)] = len(a.m)
        say("pilot SP", d, sp[str(d)])
        for e in grid:
            e["ndcg"][str(d)] = fn(e["weights"], e["margin"])
        del fn, pred, a
    for e in grid:
        g = [e["ndcg"][d] - sp[d] for d in sp]
        e["worst"] = min(g)
        e["mean"] = float(np.average(g, weights=list(n.values())))
        e["criterion"] = 0.5 * (e["worst"] + e["mean"])
    grid.sort(key=lambda e: (e["criterion"], e["mean"], -sum(e["weights"].values())), reverse=True)
    best = {c: next(e for e in grid if e["arm"] == c) for c in CODES}
    for key in CODES:
        say("pilot", key, best[key])
    leader = grid[0]
    # Freeze the settings of each active component for all factorial ablations.
    # A zero-weight component gets its own pilot setting for diagnostics.
    w = {k: leader["weights"][k] or best[k]["weights"][k] for k in "CMT"}
    lock = dict(
        pilot=sp,
        queries=n,
        selected=leader["arm"],
        margin=leader["margin"],
        weights=w,
        selected_weights=leader["weights"],
        best=best,
        rule="Maximize (minimum daily gain + query-weighted mean gain)/2 on matched -5,-4. Test one fixed challenger on -3,-2,-1. Promote only on three strict NDCG@10 gains over SP.",
    )
    dump(results / "grid.json", grid)
    dump(results / "lock.json", lock)
    say("locked", leader, checksum(results / "lock.json"))


if __name__ == "__main__":
    search(parser().parse_args())
