import hashlib
from pathlib import Path

from batch import HERE, argparser

import numpy as np
import polars as pl
from make_scores import take
from scoring import calc, ranked
from transfer import checksum, dump, load, say
from verify import verify


def submit(a):
    res = a.results
    dec = load(res / "decision.json")
    policy = dec["policy"]
    assert dec["promote"] and dec["lock_hash"] == checksum(res / "policy.json")
    assert policy == load(res / "policy.json")["selected"]["policy"]
    assert all(
        load(res / "metrics.json")["days"][str(d)]["variants"][dec["selected"]]["gain"] > 0
        for d in (3, 2, 1)
    )
    z, perm = calc(a, 0, [k for k in "RDM" if policy[k]])
    q = pl.read_parquet(a.source / "requests.parquet")
    assert np.array_equal(z["meta"][:, 2], np.arange(len(q)))
    assert np.array_equal(q.select("user_id", "anchor_item_id").to_numpy(), z["meta"][:, 3:5])
    oldidx = np.argsort(-z["ct"], axis=1, kind="stable")[:, :10]
    idx = ranked(z, policy)[:, :10]
    old, new = take(z["ids"], oldidx), take(z["ids"], idx)
    n = np.minimum(10, z["v"][:, :100].sum(1))
    assert np.array_equal(n, take(z["v"], idx).sum(1))

    def frame(x):
        items = [" ".join(map(str, r[:length])) for r, length in zip(x, n)]
        return q.select("request_id").with_columns(pl.Series("item_ids", items))

    data = frame(old).write_csv(quote_style="never").encode("utf8")
    previous = hashlib.sha256(data).hexdigest()
    assert previous == (HERE / "ct/results/answer.sha256").read_text().split()[0]
    if a.compare:
        assert data == a.compare.read_bytes()
    dest = a.out
    dest.mkdir(parents=True, exist_ok=True)
    frame(new).write_csv(dest / "answer.csv", quote_style="never")
    checks = verify(a.source, dest, False)
    counts = dict(
        previous_sha256=previous,
        prior_rows_verified=len(q),
        lists_changed=int((old != new).any(1).sum()),
        first_changed=int((old[:, 0] != new[:, 0]).sum()),
        sets_changed=int((np.sort(old) != np.sort(new)).any(1).sum()),
        extra_shortlisted=int(z["short"].sum()),
        extra_shown=int((idx >= 100).sum()),
        queries_with_new=int((idx >= 100).any(1).sum()),
        local_only=int((z["q"][:, 1] == 0).sum()),
    )
    say("changes", counts)
    dump(dest / "changes.json", counts)
    dump(dest / "checks.json", checks)
    (dest / "answer.sha256").write_text(checksum(dest / "answer.csv") + "  answer.csv\n")


if __name__ == "__main__":
    p = argparser()
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--compare", type=Path)
    submit(p.parse_args())
