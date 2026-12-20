import os
import subprocess
import tempfile
from itertools import product
from pathlib import Path

from batch import HERE, P, argparser

import numpy as np
from make_scores import take
from scoring import gate, ranked, read_scores
from select_policy import IDEAL_DCG, D
from transfer import checksum, dump, load, say

gates = ["0", "F0"] + [k + str(j) for k in "NSF" for j in [0.25, 0.5, 0.75, 1.0]]


def arm(p):
    return "".join(k for k in "RDMA" if p[k] not in ["0", 0.0]) or "CT"


def policy(g, r, d, m, c):
    return dict(A=g, R=r, D=d, M=m, cost=c)


def plain():
    return policy("0", 0.0, 0.0, 0.0, 0.0)


def options():
    return [
        policy(g, r, d, m, c)
        for g, r, d, m, c in product(
            gates,
            [0.0, 0.05, 0.12, 0.22, 0.32],
            [0.0, 0.05, 0.12, 0.22, 0.32],
            [0.0, 0.05, 0.12, 0.22, 0.32],
            [0.0, 0.6],
        )
        if (r or not c) and r + d + m <= 0.55
    ]


def ndcg(z, p, **kw):
    y = take(z["y"], ranked(z, p, **kw)[:, :10])
    return ((y * D).sum(1) / IDEAL_DCG[np.minimum(z["m"][:, 5], 10)]).mean()


def search(a):
    opts = options()
    assert opts[0] == plain()
    results = a.results
    results.mkdir(exist_ok=True, parents=True)
    scores = []
    counts = []
    assert load(a.models / "pilot/train.json")["days"] == [7, 6]
    with tempfile.TemporaryDirectory(dir=a.paths) as td:
        u = Path(td)
        pol = np.array(
            [[gates.index(p["A"]), p["R"], p["D"], p["M"], p["cost"]] for p in opts], "f8"
        )
        pol.tofile(u / "policy")
        subprocess.run(
            [
                os.environ.get("CXX", "c++"),
                "-O3",
                "-ffp-contract=off",
                "-std=c++17",
                "-pthread",
                HERE / "session_search.cpp",
                "-o",
                u / "tune",
            ],
            check=True,
        )
        for t in [5, 4]:
            z = read_scores(a.paths, t)
            assert np.all(z["m"][:, 0] == t)
            ok = np.any(z["y"][:, :100], 1) | np.any(z["short"] & z["y"][:, 100:], 1)
            n = len(z["m"])
            counts.append(n)
            norm = 1 / IDEAL_DCG[np.minimum(z["m"][:, 5], 10)]
            tr = z["R"].copy()
            tr[:, 100:] = np.where(z["short"], tr[:, 100:], -1e10)
            x = np.column_stack(
                [
                    norm,
                    z["v"][:, :100].sum(1),
                    *[gate(z["q"], g) for g in gates],
                    *[np.pad(z[k], ((0, 0), (0, 32))) for k in ["ct", "cross", "tower"]],
                    tr,
                    z["D"],
                    z["M"],
                    z["y"],
                ]
            )
            assert x.shape == (n, 2 + len(gates) + 7 * P)
            x[ok].astype("<f8", copy=False).tofile(u / "features")
            subprocess.run(
                list(
                    map(
                        str,
                        [
                            u / "tune",
                            int(ok.sum()),
                            len(gates),
                            len(opts),
                            a.threads,
                            u / "features",
                            u / "policy",
                            u / "out",
                        ],
                    )
                ),
                check=True,
            )
            val = np.fromfile(u / "out", dtype="<f8") / n
            scores.append(val)
            for i in [0, 1, len(opts) // 3, len(opts) - 1, int(np.argmax(val))]:
                assert abs(ndcg(z, opts[i]) - val[i]) < 1e-12
            say("pilot", t, n, len(val), val[0], val.max(), opts[np.argmax(val)])
    matrix = np.stack(scores, 1)
    grid = []
    for i, p in enumerate(opts):
        gain = matrix[i] - matrix[0]
        mu = float(np.average(gain, weights=counts))
        # Reward improvement on both dates. Each policy is evaluated on every query.
        grid.append(
            dict(
                arm=arm(p),
                policy=p,
                ndcg=matrix[i].tolist(),
                gains=gain.tolist(),
                average=mu,
                criterion=float((mu + min(gain)) * 0.5),
            )
        )
    grid.sort(key=lambda x: (-x["criterion"], -x["average"]))
    best = {}
    for row in grid:
        best.setdefault(row["arm"], row)
    winner = next(r for r in grid if r["arm"] != "CT")
    # Diagnostic settings for components set to zero in the selected policy.
    full = winner["policy"].copy()
    for k in "RDMA":
        if k not in winner["arm"]:
            full[k] = best[k]["policy"][k]
            if k == "R":
                full["cost"] = best[k]["policy"]["cost"]
    if sum(full[k] for k in "RDM") > 0.70:
        for k in "RDM":
            if k not in winner["arm"]:
                full[k] = 0.05
    lock = dict(
        days=[5, 4],
        queries=counts,
        baseline=matrix[0].tolist(),
        selected=winner,
        diagnostics=full,
        best_by_arm=best,
        options=len(grid),
        rule="One nonempty policy with largest half-sum of pooled and worst daily gain. Only deploy if all three subsequent NDCG@10 changes are strictly positive.",
    )
    dump(results / "grid.json", grid)
    dump(results / "policy.json", lock)
    for k in ["CT", "R", "D", "M", "A", "RDMA"]:
        say("best", k, best[k])
    say("locked", winner, full, checksum(results / "policy.json"))


if __name__ == "__main__":
    search(argparser().parse_args())
