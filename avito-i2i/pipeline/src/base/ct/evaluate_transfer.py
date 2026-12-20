"""Paired ablations. Only the single preselected model determines deployment."""

from pathlib import Path

import numpy as np
from check_release import boot
from make_scores import take
from rank_eval import stat
from select_policy import CODES, IDEAL_DCG, D, sort
from transfer import Day, checksum, dump, load, parser, predict, say


def arms(lock):
    w = lock["weights"]
    codes = ["SP", *CODES, "O", "OT", "OMT"]
    configs = {
        code: ({k: w["C" if k == "O" else k] for k in code if k in "CMTO"}, lock["margin"])
        for code in codes
    }
    configs["pinned"] = (lock["selected_weights"], "pin")
    for key, opt in lock["best"].items():
        configs["pilot_" + key] = (opt["weights"], opt["margin"])
    return configs


def report(args):
    results = args.results
    lock = load(results / "lock.json")
    trial = lock["selected"]
    rules = arms(lock)
    name = results / "lock.json"
    prior = checksum(name)
    assert lock["best"][trial] == load(results / "grid.json")[0]
    audit = load(results / "audit.json")
    assert len(audit) == 7 and all(
        row["before"] == row["after"] and row["changed_queries"] == 0 for row in audit.values()
    )
    folder = args.models / "final"
    assert load(folder / "training.json")["days"] == [7, 6, 5, 4]
    assert load(folder / "trees.json")["cross"]["days"] == [7, 6, 5, 4]
    records = []
    for d in [3, 2, 1]:
        # y never passes into feature calculation or model inference.
        a = Day(d, args)
        preds = predict(a, folder, args)
        ranks = {k: sort(a, preds, *opts) for k, opts in rules.items()}
        assert np.array_equal(ranks["SP"], a.orig)
        assert np.array_equal(ranks[trial], ranks["pilot_" + trial])
        with np.load(args.cache / f"data/scores{d}.npz") as z:
            y = z["y"]
        assert (a.m[:, 5] > 0).all() and (y.sum(1) <= a.m[:, 5]).all() and not y[~a.v].any()
        top = np.stack([take(y, r[:, :10]) for r in ranks.values()], axis=1)
        meta = a.m[:, [0, 1, 3, 5, 6]].copy()
        extra = np.column_stack(
            [
                a.q[:, 0],
                a.q[:, 24],
                ranks[trial][:, 0] != 0,
                (ranks[trial][:, :10] != a.orig[:, :10]).any(1),
                (np.sort(ranks[trial][:, :10]) != np.sort(a.orig[:, :10])).any(1),
            ]
        ).astype("i4")
        records.append((meta, top, y.sum(1), extra))
        say("scored", d, len(y))
        del a, preds, ranks
    m, t, h, extra = [np.concatenate(x) for x in zip(*records)]
    m[:, 2] = np.unique(m[:, 2], return_inverse=True)[1]
    keys = list(rules)
    bits = (t * (1 << np.arange(10))).sum(-1).astype("u2")
    with np.load(args.reference) as z:
        assert np.array_equal(m, z["meta"]) and np.array_equal(h, z["hits100"])
        assert np.array_equal(bits[:, 0], z["topbits"][:, list(z["keys"]).index("SP")])
    np.savez_compressed(
        results / "per_query.npz", meta=m, keys=np.array(keys), topbits=bits, hits100=h, extra=extra
    )
    metric = (t * D).sum(-1) / IDEAL_DCG[np.minimum(10, m[:, 3]), None]
    nt = keys.index(trial)

    def table(s, ci=False):
        ids = m[s, 2]
        g = metric[s]
        row = dict(
            n=len(ids),
            buyers=len(np.unique(ids)),
            hits100=int(h[s].sum()),
            first_changed=int(extra[s, 2].sum()),
            lists_changed=int(extra[s, 3].sum()),
            sets_changed=int(extra[s, 4].sum()),
            variants={},
            contrasts={},
        )
        for j, k in enumerate(keys):
            row["variants"][k] = dict(
                ndcg=float(g[:, j].mean()),
                hits10=int(t[s, j].sum()),
                hits1=int(t[s, j, 0].sum()),
                **stat(ids, g[:, j] - g[:, 0]),
            )
        for x, y in [
            ("C", "O"),
            ("CT", "OT"),
            ("CMT", "OMT"),
            ("CMT", "MT"),
            ("CMT", "CT"),
            ("CMT", "CM"),
            ("CT", "C"),
            (trial, "pinned"),
        ]:
            row["contrasts"][x + "-" + y] = stat(ids, g[:, keys.index(x)] - g[:, keys.index(y)])
        if ci:
            row["ci95"] = boot(ids, g[:, nt] - g[:, 0])
        return row

    info = {}
    for d in (3, 2, 1, 0):
        s = m[:, 0] == d if d else np.ones(len(m), bool)
        row = table(s, True)
        info[str(d) if d else "all"] = row
        say(
            "eval", d, {k: round(rec["ndcg"], 7) for k, rec in row["variants"].items()}, row["ci95"]
        )
    passed = all(info[str(d)]["variants"][trial]["gain"] > 0 for d in [3, 2, 1])
    assert prior == checksum(name)
    sections = {
        k: table(s)
        for k, s in [
            ("short", extra[:, 0] <= 3),
            ("long", extra[:, 0] > 3),
            ("outside", extra[:, 1] > 0),
            ("local", extra[:, 1] == 0),
        ]
    }
    dump(results / "metrics.json", dict(days=info, groups=sections, variants=rules))
    decision = dict(
        challenger=trial,
        promote=passed,
        weights=lock["selected_weights"],
        margin=lock["margin"],
        before="SP",
        selected=trial if passed else "SP",
        lock_sha256=prior,
        matched_baseline_queries=len(m),
        graph_pool_changed=0,
        audit_days=[7, 6, 5, 4, 3, 2, 1],
    )
    dump(results / "decision.json", decision)
    say("decision", decision)


if __name__ == "__main__":
    p = parser()
    p.add_argument("--reference", type=Path, default=Path("core/reports/final_queries.npz"))
    report(p.parse_args())
