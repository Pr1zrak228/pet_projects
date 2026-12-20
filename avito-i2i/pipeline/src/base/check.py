"""Independent reconstruction from anonymized relevance bits. Requires only NumPy."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def close(x, y):
    assert abs(x - y) < 3e-13, (x, y)


def verify(res):
    report = read(res / "metrics.json")
    lock = read(res / "policy.json")
    dec = read(res / "decision.json")
    assert dec["lock_hash"] == sha(res / "policy.json") and lock["days"] == [5, 4]
    grid = read(res / "grid.json")
    assert len(grid) == lock["options"] == 2184
    for r in grid:
        diff = [a - b for a, b in zip(r["ndcg"], lock["baseline"])]
        pooled = sum(x * y for x, y in zip(diff, lock["queries"])) / sum(lock["queries"])
        close(0.5 * (min(diff) + pooled), r["criterion"])
    assert (
        max((v for v in grid if v["arm"] != "CT"), key=lambda e: (e["criterion"], e["average"]))
        == lock["selected"]
    )
    assert dec["policy"] == lock["selected"]["policy"]
    audit = read(res / "audit.json")
    for i in range(1, 8):
        a = audit[str(i)]
        assert a["cutoff"] == -i * 86400 and a["before"] == a["after"] and a["same"]
    assert sum(a["queries"] for a in audit.values()) == 67473
    with np.load(res / "queries.npz") as z:
        names = list(z["keys"])
        m = z["meta"]
        bits = z["topbits"]
        old = z["prior_hits"]
        full = z["expanded_hits"]
        info = z["info"]
    assert names[0] == "CT" and len(set(names)) == len(names)
    with np.load(HERE / "ct/results/per_query.npz") as prev:
        assert np.array_equal(prev["meta"], m) and np.array_equal(prev["hits100"], old)
        assert np.array_equal(bits[:, 0], prev["topbits"][:, list(prev["keys"]).index("CT")])
    assert (bits < 1024).all() and (m[:, 3] > 0).all()
    assert (old <= full).all() and (full <= m[:, 4]).all() and (m[:, 4] <= m[:, 3]).all()
    assert len(m) == len(set(map(tuple, m[:, :3]))) == dec["checked_baseline"]
    w = [1 / math.log2(2 + j) for j in range(10)]
    table = np.array([sum(w[j] for j in range(10) if (b >> j) & 1) for b in range(1024)])
    ideal = np.array([sum(w[: min(10, int(count))]) for count in m[:, 3]])
    y = table[bits] / ideal[:, None]
    hits = np.array([i.bit_count() for i in range(1024)])[bits]
    assert (hits <= full[:, None]).all()
    trial = dec["challenger"]
    j = names.index(trial)
    assert report["arms"][trial][0] == dec["policy"]
    checks = []
    groups = dict(
        short=info[:, 0] <= 3, long=info[:, 0] > 3, outside=info[:, 1] > 0, local=info[:, 1] == 0
    )
    for day in ["3", "2", "1", "all", *groups]:
        if day in groups:
            row = report["groups"][day]
            s = groups[day]
        else:
            row = report["days"][day]
            s = m[:, 0] > 0 if day == "all" else m[:, 0] == int(day)
        assert s.sum() == row["queries"] and len(np.unique(m[s, 2])) == row["buyers"]
        for i, k in enumerate(names):
            a = row["variants"][k]
            close(y[s, i].mean(), a["ndcg"])
            close((y[s, i] - y[s, 0]).mean(), a["gain"])
            assert a["hits10"] == hits[s, i].sum() and a["hits1"] == (bits[s, i] & 1).sum()
        for pair, val in row["contribution"].items():
            a, b = [names.index(k) for k in pair.split("-")]
            close((y[s, a] - y[s, b]).mean(), val)
        if day in ["3", "2", "1", "all"]:
            d = (y[s, j] - y[s, 0]).mean()
            print(day, int(s.sum()), "CT", y[s, 0].mean(), trial, y[s, j].mean(), "delta", d)
            if day != "all":
                checks.append(d > 0)
                extra = report["extra"][day]
                assert (full[s] - old[s]).sum() == extra["hits_proposed"]
                assert info[s, 2].sum() == extra["slots"] and info[s, 3].sum() == extra["new_hits"]
    assert all(checks) == dec["promote"]
    assert dec["selected"] == (trial if dec["promote"] else "CT")
    intervals = read(res / "intervals.json")
    for pair, row in intervals.items():
        a, b = [names.index(k) for k in pair.split("-")]
        close((y[:, a] - y[:, b]).mean(), row["gain"])
    print(
        len(names), "variants,", len(m), "queries, prior CT reproduced, promote =", dec["promote"]
    )


def check_file(res, path):
    v = read(res / "checks.json")
    c = read(res / "changes.json")
    assert sha(path) == (res / "answer.sha256").read_text().split()[0]
    assert c["previous_sha256"] == (HERE / "ct/results/answer.sha256").read_text().split()[0]
    assert all(v[k] == 0 for k in ["invalid_items", "prior_messages", "duplicates", "anchors"])
    ids = set()
    lens = {}
    count = 0
    with path.open(encoding="utf-8", newline="") as inp:
        r = csv.reader(inp)
        assert next(r) == ["request_id", "item_ids"]
        for q, items in r:
            assert q and q not in ids
            ids.add(q)
            row = [int(s) for s in items.split()]
            assert " ".join(map(str, row)) == items and len(row) == len(set(row)) <= 10
            n = str(len(row))
            lens[n] = lens.get(n, 0) + 1
            count += len(row)
    assert len(ids) == v["queries"] == c["prior_rows_verified"]
    assert lens == v["lengths"] and count == v["items"] and path.stat().st_size == v["bytes"]
    print("CSV", len(ids), lens, sha(path))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not disable assertions")
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path, nargs="?", default=HERE / "answer.csv")
    p.add_argument("--results", type=Path, default=HERE / "results")
    p.add_argument("--metrics-only", action="store_true")
    a = p.parse_args()
    verify(a.results)
    if not a.metrics_only:
        check_file(a.results, a.file)
