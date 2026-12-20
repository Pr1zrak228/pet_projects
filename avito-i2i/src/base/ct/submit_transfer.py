"""Produce a CSV after validation, checking the previous predictions and original inputs."""

from pathlib import Path

import numpy as np
import polars as pl
from make_scores import take
from select_policy import sort
from transfer import Day, checksum, dump, load, parser, predict, say
from verify import verify


def submit(args):
    source = args.source
    decision = load(args.results / "decision.json")
    policy = load(args.results / "lock.json")
    assert decision["lock_sha256"] == checksum(args.results / "lock.json")
    assert decision["promote"] and decision["selected"] == policy["selected"]
    assert (
        decision["weights"] == policy["selected_weights"] and decision["margin"] == policy["margin"]
    )
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    a = Day(0, args)
    q = pl.read_parquet(source / "requests.parquet")
    assert np.array_equal(a.m[:, 2], np.arange(len(q)))
    assert np.array_equal(a.m[:, 3:5], q.select("user_id", "anchor_item_id").to_numpy())
    preds = predict(a, args.models / "final", args, decision["selected"])
    ix = sort(a, preds, decision["weights"], decision["margin"])
    old, new = [take(a.ids, o[:, :10]) for o in [a.orig, ix]]
    n = np.minimum(a.v.sum(1), 10)

    def frame(ids):
        lines = [" ".join(map(str, row[:length])) for row, length in zip(ids, n)]
        return q.select("request_id").with_columns(pl.Series("item_ids", lines))

    before = frame(old).write_csv(quote_style="never").encode("utf8")
    import hashlib

    prior = hashlib.sha256(before).hexdigest()
    assert prior == args.baseline_sha.read_text().split()[0], prior
    if args.compare:
        assert before == args.compare.read_bytes()
    frame(new).write_csv(dest / "answer.csv", quote_style="never")
    diff = dict(
        queries=len(q),
        previous_csv_sha256=prior,
        previous_rows_verified=len(q),
        changed_lists=int((old != new).any(1).sum()),
        changed_first=int((old[:, 0] != new[:, 0]).sum()),
        changed_sets=int((np.sort(old) != np.sort(new)).any(1).sum()),
        changed_pool=0,
        empty_local=int((a.q[:, 0] == 0).sum()),
        empty_with_outside=int(((a.q[:, 0] == 0) & (a.q[:, 24] > 0)).sum()),
        outside_queries=int((a.q[:, 24] > 0).sum()),
        short_local=int((a.q[:, 0] <= 3).sum()),
        short_with_outside=int(((a.q[:, 0] <= 3) & (a.q[:, 24] > 0)).sum()),
    )
    dump(dest / "changes.json", diff)
    say(diff)
    dump(dest / "checks.json", [verify(args.source, dest, False)])
    (dest / "answer.sha256").write_text(checksum(dest / "answer.csv") + "  answer.csv\n")


if __name__ == "__main__":
    p = parser()
    p.add_argument("source", type=Path)
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--compare", type=Path)
    p.add_argument("--baseline-sha", type=Path, default=Path("core/reports/answer.sha256"))
    submit(p.parse_args())
