from batch import HERE, Batch, argparser

from ct.graph_snapshot import check_snapshot
from transfer import checksum, dump, load, say


def audit(a):
    report = {}
    for d in range(7, 0, -1):
        b = Batch(d, a)
        f = a.paths / f"path{d}.bin"
        g = a.paths / f"audit{d}.bin"
        before, after = checksum(f), checksum(g)
        ref = load(HERE / "ct/results/audit.json")[str(d)]
        assert before == after and ref["changed_queries"] == 0 and len(b.v) == ref["queries"]
        assert checksum(a.data / f"features{d}.bin") == ref["before"] == ref["after"]
        check_snapshot(a.cache, d)
        report[str(d)] = dict(
            before=before,
            after=after,
            same=True,
            queries=len(b.v),
            cutoff=-d * 86400,
            graph_ids=int(b.v[:, :100].sum()),
            added=int(b.v[:, 100:].sum()),
        )
    dump(a.results / "audit.json", report)
    say("prefix matches", sum(x["queries"] for x in report.values()))


if __name__ == "__main__":
    audit(argparser().parse_args())
