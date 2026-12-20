"""NumPy-only checks. Rebuild all NDCG values from anonymized binary top-10 labels."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np

from src.pipeline_config import ROOT, read, sha


def close(a, b):
    assert abs(a - b) < 4.0e-13, (a, b)


def check(res):
    lock = read(res / "lock.json")
    dec = read(res / "decision.json")
    report = read(res / "metrics.json")
    assert dec["lock"] == sha(res / "lock.json") and lock["folds"] == [5, 4]
    grid = read(res / "grid.json")
    assert len(grid) == lock["grid"]
    base = lock["arms"]["base"]["ndcg"]
    for r in grid:
        delta = [a - b for a, b in zip(r["ndcg"], base)]
        pooled = sum(x * n for x, n in zip(delta, lock["queries"])) / sum(lock["queries"])
        close(r["gain"], pooled)
        close(0.5 * (pooled + min(delta)), r["criterion"])
    winner = max((r for r in grid if r["arm"] != "base"), key=lambda r: (r["criterion"], r["gain"]))
    assert winner == lock["choice"] and dec["weights"] == winner["weights"]
    audit = read(res / "audit.json")
    for i in range(1, 8):
        a = audit[str(i)]
        assert a["cutoff"] == -i * 86400 and a["same"] and a["inputs"] == 54
        if i <= 6:
            f = read(res / f"coverage{i}.json")
            assert min(f["trained_on"]) > i and f["day"] == i and f["rows"] == a["queries"]
    assert sum(r["queries"] for r in audit.values()) == 67473
    with np.load(res / "per_query.npz") as z:
        m, names, b, info = z["meta"], list(z["keys"]), z["topbits"], z["info"]
    with np.load(ROOT / "base/results/queries.npz") as prior:
        assert np.array_equal(prior["meta"][:, :4], m)
        assert np.array_equal(prior["topbits"][:, list(prior["keys"]).index("RDMA")], b[:, 0])
    assert len(set(map(tuple, m[:, :3]))) == len(m) == dec["matched"]
    assert (m[:, 3] > 0).all() and (b < 1024).all()
    assert (info[:, 7] + info[:, 8] <= m[:, 3]).all()
    weights = [1 / math.log2(2 + p) for p in range(10)]
    ideal = np.array([sum(weights[: min(10, u)]) for u in m[:, 3]])
    lut = np.array([sum(w for i, w in enumerate(weights) if k >> i & 1) for k in range(1024)])
    scores = lut[b] / ideal[:, None]
    hits = np.array([k.bit_count() for k in range(1024)])[b]
    assert (hits <= info[:, 7:].sum(1)[:, None]).all()
    assert names[0] == "base" and len(names) == len(set(names))
    k = names.index(dec["challenger"])
    assert report["arms"][dec["challenger"]][0] == winner["weights"]
    segments = dict(
        short=info[:, 0] <= 3, long=info[:, 0] > 3, outside=info[:, 1] > 0, local=info[:, 1] == 0
    )
    good = []
    for d in ["3", "2", "1", "all", *segments]:
        if d in segments:
            s = segments[d]
            r = report["groups"][d]
        else:
            s = m[:, 0] == int(d) if d != "all" else m[:, 0] > 0
            r = report["days"][d]
        assert s.sum() == r["queries"] and len(np.unique(m[s, 2])) == r["buyers"]
        assert info[s, 2:].sum(0).tolist() == r["summary"]
        for j, name in enumerate(names):
            v = r["variants"][name]
            close(v["ndcg"], scores[s, j].mean())
            close(v["gain"], (scores[s, j] - scores[s, 0]).mean())
            assert v["hits1"] == (b[s, j] & 1).sum() and v["hits10"] == hits[s, j].sum()
        for label, v in r["diff"].items():
            i, j = map(names.index, label.split("-"))
            close(v, (scores[s, i] - scores[s, j]).mean())
        if d not in segments:
            diff = (scores[s, k] - scores[s, 0]).mean()
            if d != "all":
                good.append(diff > 0)
            print(d, s.sum(), scores[s, 0].mean(), scores[s, k].mean(), diff)
    assert bool(all(good)) == dec["promote"]
    for contrast, v in read(res / "intervals.json").items():
        i, j = map(names.index, contrast.split("-"))
        close(v["delta"], (scores[:, i] - scores[:, j]).mean())
    print("Verified", len(names), "arms, upgrade", dec["promote"])


def submission(res, path):
    info = read(res / "checks.json")
    changes = read(res / "changes.json")
    assert changes["previous"] == (ROOT / "base/results/answer.sha256").read_text().split()[0]
    assert sha(path) == (res / "answer.sha256").read_text().split()[0]
    assert path.stat().st_size == info["bytes"]
    assert all(info[k] == 0 for k in ["duplicates", "prior_messages", "anchors", "invalid_items"])
    rows = set()
    lens = {}
    num = 0
    with path.open(encoding="utf-8", newline="") as f:
        c = csv.reader(f)
        assert next(c) == ["request_id", "item_ids"]
        for rid, text in c:
            assert rid and rid not in rows
            rows.add(rid)
            ids = [int(x) for x in text.split()]
            assert text == " ".join(map(str, ids)) and len(set(ids)) == len(ids) <= 10
            length = str(len(ids))
            lens[length] = lens.get(length, 0) + 1
            num += len(ids)
    assert (
        len(rows) == info["queries"] == changes["checked"]
        and num == info["items"]
        and lens == info["lengths"]
    )
    print("verified", len(rows), "queries", lens, sha(path))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run Python without -O")
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=ROOT.parent / "results")
    p.add_argument("--metrics-only", action="store_true")
    p.add_argument("answer", type=Path, nargs="?", default=ROOT.parent / "prediction/answer.csv")
    a = p.parse_args()
    check(a.results)
    if not a.metrics_only:
        submission(a.results, a.answer)
