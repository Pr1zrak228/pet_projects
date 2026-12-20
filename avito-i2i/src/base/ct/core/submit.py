"""Reorder a frozen shortlist with the validated policy. Validate test IDs and changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
from corrections import adjustments, ordering, read, write
from make_scores import take


def predict(root, out, policy, threads, reference=None):
    a = read(root, 0)
    m, ids, s, v, x = [a[k] for k in ("m", "ids", "s", "v", "x")]
    q = pl.read_csv(root / "cache/partitions/requests.csv")
    assert len(q) == len(m) and (m[:, 0] == 0).all()
    assert (m[:, 2] == np.arange(len(q))).all()
    assert (q["user_id"].to_numpy() == m[:, 3]).all() and (
        q["anchor_item_id"].to_numpy() == m[:, 4]
    ).all()
    b, delta, _ = adjustments(root / "final", s, v, x, 0, threads, policy)
    order = ordering(b, delta, v, policy)
    assert (np.sort(order, axis=1) == np.arange(100)).all()
    ranked = take(ids, order)
    assert np.array_equal(np.sort(ids, axis=1), np.sort(ranked, axis=1))
    lines = []
    changes = sets = first = 0
    prev = None
    if reference:
        prior = pl.read_csv(reference, missing_utf8_is_empty_string=True)
        assert prior["request_id"].equals(q["request_id"])
        prev = prior["item_ids"].to_list()
    for i, n in enumerate(np.minimum(v.sum(1), 10)):
        old = ids[i, :n]
        new = ranked[i, :n]
        assert len(set(new)) == len(new) and m[i, 4] not in new
        if prev is not None:
            assert " ".join(map(str, old)) == prev[i], i
        changes += int(not np.array_equal(old, new))
        sets += int(set(old) != set(new))
        first += int(not np.array_equal(old[:1], new[:1]))
        lines.append(" ".join(map(str, new)))
    if "P" in policy:
        assert first == 0
    summary = dict(
        policy=policy,
        queries=len(lines),
        changed_lists=changes,
        changed_sets=sets,
        changed_first=first,
        changed_top100_sets=0,
        baseline_csv_checked=reference is not None,
    )
    print(summary)
    out.mkdir(exist_ok=True, parents=True)
    q.select("request_id").with_columns(pl.Series("item_ids", lines)).write_csv(
        out / "answer.csv", quote_style="never"
    )
    write(out / "changes.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("decision", type=Path)
    p.add_argument("--compare", type=Path)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    decision = json.loads(a.decision.read_text())
    if not decision["promote"] or decision["changed_queries"] != 0:
        raise SystemExit("Policy failed the validation gate. Output untouched.")
    predict(a.root, a.out, decision["selected"], a.threads, a.compare)
