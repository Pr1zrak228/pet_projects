"""Gated submission. Reproduce the old answer byte-for-byte, then check all Parquet constraints."""

import hashlib
from pathlib import Path

from pipeline_config import ROOT, log, options, pick, read, sha, write

import numpy as np
import polars as pl
from verify import verify

from rank_candidates import order
from rank_features import L, arrayfile
from select_weights import subset


def submit(a):
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    dec = read(a.results / "decision.json")
    lock = read(a.results / "lock.json")
    assert dec["promote"] and dec["lock"] == sha(a.results / "lock.json")
    assert dec["weights"] == lock["choice"]["weights"] and dec["release"] == lock["choice"]["arm"]
    assert all(
        read(a.results / "metrics.json")["days"][str(d)]["variants"][dec["release"]]["gain"] > 0
        for d in (3, 2, 1)
    )
    z = arrayfile(a.features / "pred0.npz")
    q = pl.read_parquet(a.source / "requests.parquet")
    assert np.array_equal(z["meta"][:, 2], np.arange(len(q)))
    assert np.array_equal(z["meta"][:, 3:5], q.select("user_id", "anchor_item_id").to_numpy())
    old = order(z, subset(dec["weights"], ""))
    new = order(z, dec["weights"])
    cnt = np.minimum(10, z["v"][:, :L].sum(1))
    assert np.array_equal(cnt, pick(z["v"], new).sum(1))
    x, y = pick(z["ids"], old), pick(z["ids"], new)

    def frame(values):
        lines = [" ".join(map(str, ids[:n])) for ids, n in zip(values, cnt)]
        return q.select("request_id").with_columns(pl.Series("item_ids", lines))

    prior = frame(x).write_csv(quote_style="never").encode("utf8")
    digest = hashlib.sha256(prior).hexdigest()
    assert digest == (ROOT / "base/results/answer.sha256").read_text().split()[0], digest
    if a.compare:
        assert prior == a.compare.read_bytes()
    frame(y).write_csv(out / "answer.csv", quote_style="never")
    info = verify(a.source, out, False)
    valid = np.arange(10) < cnt[:, None]
    changes = dict(
        previous=digest,
        checked=len(q),
        changed_lists=int(((x != y) & valid).any(1).sum()),
        changed_first=int((x[:, 0] != y[:, 0]).sum()),
        changed_sets=sum(int(set(row[:n]) != set(o[:n])) for row, o, n in zip(x, y, cnt)),
        from_catalog=int(((new >= L) & valid).sum()),
        catalog_queries=int(((new >= L) & valid).any(1).sum()),
    )
    log("changes", changes)
    write(out / "checks.json", info)
    write(out / "changes.json", changes)
    (out / "answer.sha256").write_text(sha(out / "answer.csv") + "  answer.csv\n")


if __name__ == "__main__":
    p = options()
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--compare", type=Path)
    submit(p.parse_args())
