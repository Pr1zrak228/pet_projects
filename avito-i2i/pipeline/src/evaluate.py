"""Paired evaluation on the three validation folds, no weight search."""

from itertools import combinations

from pipeline_config import ROOT, log, options, pick, read, sha, write

import numpy as np
from check_release import boot
from select_policy import IDEAL_DCG, D

from rank_candidates import order
from rank_features import L, arrayfile, gety
from select_weights import subset


def variants(lock):
    full = lock["diagnosis"]
    plans = {"base": (subset(full, ""), "")}
    for n in range(1, 5):
        for letters in combinations("RSFN", n):
            k = "".join(letters)
            plans[k] = (subset(full, k), "")
    for k in "RSFN":
        plans["solo_" + k] = (lock["arms"][k]["weights"], "")
    for control in ["gate", "experts"]:
        plans[control] = (plans["R"][0], control)
    for control in ["norm_only", "lambda_only", "binary"]:
        plans[control] = (plans["solo_N"][0], control)
    for control in ["old_only", "extra_only"]:
        plans[control] = (plans["F"][0], control)
    for control in ["old_only", "extra_only", "gate", "experts"]:
        plans["chosen_" + control] = (lock["choice"]["weights"], control)
    return plans


def main(a):
    path = a.results / "lock.json"
    sig = sha(path)
    lock = read(path)
    assert read(a.results / "audit.json")["1"]["same"]
    assert lock["choice"] == next(v for v in read(a.results / "grid.json") if v["arm"] != "base")
    trial = lock["choice"]["arm"]
    configs = variants(lock)
    assert configs[trial][0] == lock["choice"]["weights"]
    names = list(configs)
    j = names.index(trial)
    info = []
    extra = {}
    for d in [3, 2, 1]:
        z = arrayfile(a.features / f"pred{d}.npz")
        assert np.all(z["meta"][:, 0] == d)
        ranks = [order(z, *p) for p in configs.values()]
        y, _, tot = gety(a, d)
        valid = z["v"]
        assert not y[~valid].any()
        top = np.stack([pick(y, r) for r in ranks], axis=1)
        m = z["meta"][:, [0, 1, 3]]
        m = np.column_stack([m, tot])
        details = []
        for k, ix in zip(names, ranks):
            w, c = configs[k]
            if not w["F"] or c == "old_only":
                assert (ix < L).all()
            assert (pick(valid, ix).sum(1) == np.minimum(10, valid[:, :L].sum(1))).all()
            if k in [trial, "F", "RSFN"]:
                details.append(
                    (
                        k,
                        dict(
                            slots=int((ix >= L).sum()),
                            new_hits=int((pick(y, ix) * (ix >= L)).sum()),
                            queries=int((ix >= L).any(1).sum()),
                        ),
                    )
                )
        r, b = ranks[j], ranks[0]
        cols = np.column_stack(
            [
                z["q"],
                (r != b).any(1),
                (r[:, 0] != b[:, 0]),
                (np.sort(r) != np.sort(b)).any(1),
                (r >= L).sum(1),
                (top[:, j] * (r >= L)).sum(1),
                y[:, :L].sum(1),
                y[:, L:].sum(1),
            ]
        ).astype("i4")
        extra[str(d)] = dict(details)
        info.append((m, top, cols))
        log("positions", d, details)
    m, t, cols = [np.concatenate(k) for k in zip(*info)]
    m[:, 2] = np.unique(m[:, 2], return_inverse=True)[1]
    bits = (t * (1 << np.arange(10))).sum(2).astype("u2")
    with np.load(ROOT / "base/results/queries.npz") as ref:
        assert np.array_equal(ref["meta"][:, :4], m)
        assert np.array_equal(ref["topbits"][:, list(ref["keys"]).index("RDMA")], bits[:, 0])
    np.savez_compressed(a.results / "per_query.npz", meta=m, topbits=bits, keys=names, info=cols)
    ndcg = (t * D).sum(-1) / IDEAL_DCG[np.minimum(m[:, 3], 10), None]
    pairs = [("RSFN", "RSFN".replace(k, "")) for k in "RSFN"]
    pairs += [(trial, trial.replace(k, "") or "base") for k in trial]
    pairs += [
        ("norm_only", "binary"),
        ("F", "old_only"),
        ("R", "gate"),
        (trial, "chosen_old_only"),
        (trial, "chosen_gate"),
    ]

    def metrics(s, ci=False):
        y = ndcg[s]
        delta = y[:, j] - y[:, 0]
        ids = m[s, 2]
        detail = dict(
            queries=len(ids),
            buyers=len(np.unique(ids)),
            up=int((delta > 0).sum()),
            down=int((delta < 0).sum()),
            summary=cols[s, 2:].sum(0).tolist(),
            variants={},
            diff={},
        )
        for idx, name in enumerate(names):
            detail["variants"][name] = dict(
                ndcg=float(y[:, idx].mean()),
                gain=float((y[:, idx] - y[:, 0]).mean()),
                hits1=int(t[s, idx, 0].sum()),
                hits10=int(t[s, idx].sum()),
            )
        for k, v in pairs:
            detail["diff"][k + "-" + v] = float(
                (y[:, names.index(k)] - y[:, names.index(v)]).mean()
            )
        if ci:
            detail["ci95"] = boot(ids, delta)
        return detail

    dates = {}
    for d in [3, 2, 1, 0]:
        r = metrics(m[:, 0] == d if d else m[:, 0] > 0, True)
        dates[str(d) if d else "all"] = r
        log(
            d,
            {
                k: round(r["variants"][k]["ndcg"], 8)
                for k in ["base", "R", "S", "F", "N", "RSFN", trial]
            },
            r["ci95"],
        )
    groups = {
        k: metrics(s)
        for k, s in [
            ("short", cols[:, 0] <= 3),
            ("long", cols[:, 0] > 3),
            ("outside", cols[:, 1] > 0),
            ("local", cols[:, 1] == 0),
        ]
    }
    assert sha(path) == sig
    passed = all(dates[str(d)]["variants"][trial]["gain"] > 0 for d in [3, 2, 1])
    dec = dict(
        promote=passed,
        requested="strict NDCG@10 gains on all 3 cutoff dates",
        baseline="RDMA",
        challenger=trial,
        release=trial if passed else "RDMA",
        weights=lock["choice"]["weights"],
        lock=sig,
        matched=len(m),
    )
    write(a.results / "metrics.json", dict(days=dates, groups=groups, extra=extra, arms=configs))
    write(a.results / "decision.json", dec)
    log("decision", dec)
    intervals = {}
    for k, v in [(k, "base") for k in "RSFN"] + pairs:
        if k + "-" + v in intervals:
            continue
        delta = ndcg[:, names.index(k)] - ndcg[:, names.index(v)]
        intervals[k + "-" + v] = dict(delta=float(delta.mean()), ci95=boot(m[:, 2], delta))
    write(a.results / "intervals.json", intervals)


if __name__ == "__main__":
    main(options().parse_args())
