"""Independent NDCG, ablation and submission verification. Only NumPy is needed."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3.0e-14, rtol=0)


def check(results):
    decision = read(results / "decision.json")
    lock = read(results / "lock.json")
    grid = read(results / "grid.json")
    info = read(results / "metrics.json")
    assert decision["lock_sha256"] == sha(results / "lock.json")
    assert len(grid) == 285
    for row in grid:
        gains = [row["ndcg"][d] - lock["pilot"][d] for d in ["5", "4"]]
        avg = np.average(gains, weights=[lock["queries"][d] for d in ["5", "4"]])
        close(0.5 * (min(gains) + avg), row["criterion"])
    assert grid[0] == max(
        grid, key=lambda e: (e["criterion"], e["mean"], -sum(e["weights"].values()))
    )
    challenger = decision["challenger"]
    assert grid[0]["arm"] == challenger == lock["selected"]
    assert grid[0]["weights"] == decision["weights"] == lock["selected_weights"]
    assert grid[0]["margin"] == decision["margin"] == lock["margin"]
    a = read(results / "audit.json")
    for d in range(1, 8):
        rec = a[str(d)]
        assert (
            rec["before"] == rec["after"]
            and rec["changed_queries"] == 0
            and rec["cutoff"] == -d * 86400
        )
        assert rec["queries"] == read(HERE / f"core/reports/audit{d}.json")["queries"]
    assert all(
        v["label_end_seconds"] <= -5 * 86400
        for v in read(HERE / "calibration/fit_bounds.json").values()
    )
    with np.load(results / "per_query.npz") as z:
        m, names, bits, h, r = [z[k] for k in ("meta", "keys", "topbits", "hits100", "extra")]
    names = list(names)
    assert len(names) == len(set(names)) and (bits < 1024).all()
    idx = names.index(challenger)
    assert np.array_equal(bits[:, idx], bits[:, names.index("pilot_" + challenger)])
    assert len(m) == len(set(map(tuple, m[:, :3]))) == decision["matched_baseline_queries"]
    assert (m[:, 3] > 0).all() and (h <= m[:, 3]).all() and set(m[:, 0]) == {1, 2, 3}
    with np.load(HERE / "core/reports/final_queries.npz") as sp:
        assert np.array_equal(m, sp["meta"]) and np.array_equal(h, sp["hits100"])
        assert np.array_equal(bits[:, 0], sp["topbits"][:, list(sp["keys"]).index("SP")])
    assert (bits[h == 0] == 0).all()
    # Lookup table for all possible binary patterns. Compare reported metrics down to 1e-14.
    import math

    values = [1 / math.log2(j + 2) for j in range(10)]
    dcg = np.array([sum(values[j] for j in range(10) if i >> j & 1) for i in range(1024)])
    hits = np.array([k.bit_count() for k in range(1024)])[bits]
    assert (hits <= h[:, None]).all()
    ideal = np.array([sum(values[: min(10, q)]) for q in m[:, 3]])
    y = dcg[bits] / ideal[:, None]
    daily = []
    segments = dict(short=r[:, 0] <= 3, long=r[:, 0] > 3, outside=r[:, 1] > 0, local=r[:, 1] == 0)
    for d in ("3", "2", "1", "all", *segments):
        if d in segments:
            subset = segments[d]
            row = info["groups"][d]
        else:
            subset = m[:, 0] == int(d) if d != "all" else np.ones(len(m), bool)
            row = info["days"][d]
        assert row["n"] == subset.sum() and row["buyers"] == len(np.unique(m[subset, 2]))
        assert row["hits100"] == h[subset].sum()
        for j, k in enumerate(names):
            v = row["variants"][k]
            close(v["ndcg"], y[subset, j].mean())
            close(v["gain"], (y[subset, j] - y[subset, 0]).mean())
            assert (
                v["hits1"] == (bits[subset, j] & 1).sum() and v["hits10"] == hits[subset, j].sum()
            )
        for pair, val in row["contrasts"].items():
            first, second = [names.index(k) for k in pair.split("-")]
            close(val["gain"], (y[subset, first] - y[subset, second]).mean())
        if d in ["3", "2", "1", "all"]:
            delta = (y[subset, idx] - y[subset, 0]).mean()
            print(
                d,
                subset.sum(),
                "SP",
                y[subset, 0].mean(),
                challenger,
                y[subset, idx].mean(),
                "change",
                delta,
            )
            if d != "all":
                daily.append(delta)
    assert bool(min(daily) > 0) == decision["promote"]
    assert decision["promote"] and decision["selected"] == challenger
    print(
        "Verified",
        len(names),
        "variants;",
        len(m),
        "paired comparisons;",
        sum(r["queries"] for r in a.values()),
        "audit queries",
    )


def check_csv(results, file):
    h = (results / "answer.sha256").read_text().split()[0]
    assert sha(file) == h
    verification = read(results / "checks.json")[0]
    changes = read(results / "changes.json")
    assert (
        changes["previous_csv_sha256"]
        == (HERE / "core/reports/answer.sha256").read_text().split()[0]
    )
    assert all(
        verification[k] == 0 for k in ["duplicates", "anchors", "prior_messages", "invalid_items"]
    )
    assert verification["bytes"] == file.stat().st_size
    ids = set()
    lengths = {}
    with file.open(encoding="utf-8", newline="") as stream:
        f = csv.reader(stream)
        assert next(f) == ["request_id", "item_ids"]
        for rid, items in f:
            assert rid and rid not in ids
            ids.add(rid)
            a = [int(s) for s in items.split()]
            assert len(set(a)) == len(a) <= 10 and items == " ".join(map(str, a))
            k = str(len(a))
            lengths[k] = lengths.get(k, 0) + 1
    assert (
        lengths == verification["lengths"]
        and len(ids) == verification["queries"] == changes["previous_rows_verified"]
    )
    print(len(ids), "requests", lengths, "SHA256", h)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Remove -O")
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="?", default=HERE / "answer.csv")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--metrics-only", action="store_true")
    a = p.parse_args()
    check(a.results)
    if not a.metrics_only:
        check_csv(a.results, a.file)
