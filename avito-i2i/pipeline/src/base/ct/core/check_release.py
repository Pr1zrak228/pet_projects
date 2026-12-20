"""Recompute all metrics from packed relevance bits using NumPy alone."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent


def load(file):
    return json.loads(file.read_text())


def read_queries(file):
    with np.load(file) as z:
        m, k, t, h = [z[a] for a in ("meta", "keys", "topbits", "hits100")]
    assert (t < 1024).all() and np.all(h <= m[:, 3])
    d = np.log(2.0) / np.log(np.arange(2.0, 12.0))
    denom = np.array([sum(d[: min(10, n)]) for n in m[:, 3]])
    assert (denom > 0).all()
    dcg = np.zeros_like(t, dtype="f8")
    hits = np.zeros_like(t, dtype="i4")
    for pos, discount in enumerate(d):
        bit = (t >> pos) & 1
        dcg += discount * bit
        hits += bit
    assert (hits <= h[:, None]).all()
    return m, list(k), dcg / denom[:, None], hits, t & 1, h, h / m[:, 3]


def boot(uid, delta):
    _, ix = np.unique(uid, return_inverse=True)
    n = np.bincount(ix)
    s = np.bincount(ix, weights=delta)
    rng = np.random.default_rng(20261220)
    draws = []
    for _ in range(100):
        ids = rng.integers(len(n), size=(100, len(n)), dtype=np.int32)
        draws.extend(s[ids].sum(1) / n[ids].sum(1))
    return np.quantile(draws, [0.025, 0.975]).tolist()


def check(out, ref):
    pilot = load(out / "pilot.json")
    decision = load(out / "decision.json")
    selected = decision["selected"]
    assert decision["promote"] and decision["changed_queries"] == 0
    checks = {}
    for stage, dates in [("pilot", [5, 4]), ("final", [3, 2, 1])]:
        cfg = load(out / (stage + ".json"))
        assert min(cfg["training"]["days"]) > max(dates)
        m, k, n, h10, h1, h100, r = read_queries(out / (stage + "_queries.npz"))
        assert len(k) == 24 and len(set(k)) == 24 and set(m[:, 0]) == set(dates)
        assert len(set(map(tuple, m[:, :3]))) == len(m)
        assert (h1[:, [i for i, c in enumerate(k) if "P" in c]] == h1[:, [0]]).all()
        if stage == "final":
            assert (
                cfg["selected"] == selected
                and cfg["frozen_challenger"] == pilot["frozen_challenger"]
            )
            assert selected in ("SP", cfg["frozen_challenger"])
            with np.load(ref) as z:
                assert np.array_equal(m, z["meta"])
                np.testing.assert_allclose(
                    z["graph_retrieval"],
                    np.column_stack([n[:, 0], r, h100, h10[:, 0]]),
                    atol=2.0e-15,
                    rtol=0.0,
                )
        for day in dates + ["pooled"]:
            info = cfg["days"][str(day)] if day != "pooled" else cfg["pooled"]
            choose = (m[:, 0] == day) if day != "pooled" else np.ones(len(m), bool)
            assert (
                int(choose.sum()) == info["queries"] and int(h100[choose].sum()) == info["hits100"]
            )
            np.testing.assert_allclose(r[choose].mean(), info["recall100"], atol=2.0e-15, rtol=0)
            for j, code in enumerate(k):
                detail = info["variants"][code]
                assert int(h10[choose, j].sum()) == detail["hits10"]
                assert int(h1[choose, j].sum()) == detail["hits1"]
                assert abs(n[choose, j].mean() - detail["ndcg10"]) < 2.0e-14
            if stage == "final":
                delta = n[choose, k.index(selected)] - n[choose, 0]
                assert delta.mean() > 0
                if selected != "SP":
                    assert n[choose, k.index(selected)].mean() > n[choose, k.index("SP")].mean()
                checks[str(day)] = dict(
                    queries=len(delta),
                    delta=float(delta.mean()),
                    ci95=boot(m[choose, 2], delta),
                    recall_equal=True,
                    hits10_delta=int(h10[choose, k.index(selected)].sum() - h10[choose, 0].sum()),
                )
    audits = [load(out / f"audit{d}.json") for d in range(7, 0, -1)]
    for d, a in zip(range(7, 0, -1), audits):
        assert a["cutoff_seconds"] == -86400 * d and a["changed_queries"] == 0
    assert sum(a["candidate_rows"] for a in audits) == decision["checked_rows"]
    assert sum(a["queries"] for a in audits) == decision["checked_queries"]
    return checks


def check_csv(file, out):
    v = load(out / "checks.json")[0]
    assert not any(v[key] for key in ["duplicates", "prior_messages", "anchors", "invalid_items"])
    expected = (out / "answer.sha256").read_text().split()[0]
    assert hashlib.sha256(file.read_bytes()).hexdigest() == expected
    with file.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        assert next(rows) == ["request_id", "item_ids"]
        ids = set()
        for rid, line in rows:
            ii = list(map(int, line.split()))
            assert rid not in ids and len(ii) == len(set(ii)) <= 10
            ids.add(rid)
    assert len(ids) == v["queries"]
    return expected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="?", default=BASE / "answer.csv")
    p.add_argument("--out", type=Path, default=BASE / "reports")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    report = check(a.out, BASE / "control/deployed.npz")
    if not a.metrics_only:
        print("Verified CSV", check_csv(a.file, a.out))
    print(json.dumps(report, indent=2))
    if a.save:
        a.save.write_text(json.dumps(report, indent=2) + "\n")
