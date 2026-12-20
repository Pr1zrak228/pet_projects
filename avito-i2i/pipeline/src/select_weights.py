"""Never access evaluation labels here. Tune on two rolling folds only."""

import os
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from pipeline_config import ROOT, log, options, pick, read, sha, write

import numpy as np
from select_policy import D

from rank_candidates import key, order
from rank_features import K, arrayfile, gety

cols = ["R", "S", "F", "N", "L", "bonus"]


def grid():
    return [
        dict(zip(cols, [r, s, f, n, lambda_weight, c]))
        for r, s, f, n, lambda_weight, c in product(
            [0.0, 0.20, 0.45, 0.8],
            [0.0, 0.25, 0.5, 0.9, 1.25],
            [0.0, 0.35, 0.7, 1.1],
            [0.0, 0.25, 0.55, 0.9],
            [0.0, 0.15, 0.35],
            [0.0, 1.25, 2.25],
        )
        if (f or not c) and (r + s + f + n + lambda_weight <= 2.65)
    ]


def subset(full, keys):
    p = {k: 0.0 for k in cols}
    for k in keys:
        p[k] = full[k]
        if k == "N":
            p["L"] = full["L"]
        if k == "F":
            p["bonus"] = full["bonus"]
    return p


def tune(a):
    choices = grid()
    pol = np.array([[p[k] for k in cols] for p in choices], dtype="f8")
    scores = []
    counts = []
    with tempfile.TemporaryDirectory(dir=a.features) as tmp:
        t = Path(tmp)
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-pthread",
                "-std=c++17",
                "-ffp-contract=off",
                ROOT / "weight_search.cpp",
                "-o",
                t / "search",
            ],
            check=True,
        )
        pol.tofile(t / "pol")
        for d in (5, 4):
            for k in ["S", "N", "F", "repeat"]:
                assert read(a.models / f"meta{d}/{k}.json")["days"] == list(range(6, d, -1))
            z = arrayfile(a.features / f"pred{d}.npz")
            y, ideal, _ = gety(a, d)
            assert (z["meta"][:, 0] == d).all() and not y[~z["v"]].any()
            x = np.column_stack([z["p"], np.full((len(y), 16), -7.0)])
            rows = y.any(1)
            x[~z["v"]] = -1e10
            arr = np.column_stack(
                [
                    1 / ideal,
                    x,
                    *[np.pad(z[k], ((0, 0), (0, K - z[k].shape[1]))) for k in cols[:5]],
                    y,
                ]
            )
            assert arr.shape == (len(z["p"]), 1 + K * 7)
            arr[rows].astype("f8", copy=False).tofile(t / "input")
            subprocess.run(
                list(
                    map(
                        str,
                        [
                            t / "search",
                            int(rows.sum()),
                            len(pol),
                            a.threads,
                            t / "input",
                            t / "pol",
                            t / "out",
                        ],
                    )
                ),
                check=True,
            )
            result = np.fromfile(t / "out", "f8") / len(y)
            for i in [0, len(pol) - 1, int(np.argmax(result)), len(pol) // 2, 1]:
                yy = pick(y, order(z, choices[i]))
                assert abs(result[i] - ((yy * D).sum(1) / ideal).mean()) < 1e-12
            scores.append(result)
            counts.append(len(y))
            log("pilot", d, len(choices), result[0], result.max())
    table = np.stack(scores, 1)
    variants = []
    for i, p in enumerate(choices):
        delta = table[i] - table[0]
        mean = float(np.average(delta, weights=counts))
        variants.append(
            dict(
                arm=key(p),
                weights=p,
                ndcg=table[i].tolist(),
                gains=delta.tolist(),
                gain=mean,
                criterion=(mean + float(min(delta))) / 2.0,
            )
        )
    variants.sort(key=lambda r: (r["criterion"], r["gain"]), reverse=True)
    by = {}
    for r in variants:
        by.setdefault(r["arm"], r)
    leader = next(r for r in variants if r["arm"] != "base")
    full = leader["weights"].copy()
    for k in "RSFN":
        if k not in leader["arm"]:
            full.update({j: w for j, w in by[k]["weights"].items() if w})
    lock = dict(
        folds=[5, 4],
        queries=counts,
        grid=len(variants),
        choice=leader,
        arms=by,
        diagnosis=full,
        early_reference=dict(C=1.0, T=0.20, margin=0.2, CT=0.60, R=0.1, D=0.20, M=0.1, cost=0.5),
        criterion="Half pooled gain plus half worst daily gain. Single nonempty choice frozen before evaluating -3,-2,-1. Upgrade only with three strict gains vs deployed RDMA.",
    )
    write(a.results / "grid.json", variants)
    write(a.results / "lock.json", lock)
    for k in ["R", "S", "F", "N", "RSFN"]:
        log("arm", k, by[k])
    log("frozen", leader, full, sha(a.results / "lock.json"))


if __name__ == "__main__":
    tune(options().parse_args())
