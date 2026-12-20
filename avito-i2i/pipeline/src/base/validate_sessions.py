from itertools import combinations

from batch import HERE, argparser

import numpy as np
from check_release import boot
from make_scores import take
from scoring import ranked, read_scores
from select_policy import IDEAL_DCG, D
from select_session_weights import plain
from transfer import checksum, dump, load, say


def subpolicy(full, letters):
    p = plain()
    for k in letters:
        p[k] = full[k]
    if "R" in letters:
        p["cost"] = full["cost"]
    return p


def variants(lock):
    f = lock["diagnostics"]
    out = {"CT": (plain(), {})}
    for n in range(1, 5):
        for ls in combinations("RDMA", n):
            key = "".join(ls)
            out[key] = (subpolicy(f, key), {})
    for ls in "RDMA":
        pol = lock["best_by_arm"][ls]["policy"]
        out["solo_" + ls] = (pol, {})
    out["same_pool"] = (f, dict(only_old=True))
    out["new_ids_only"] = (f, dict(only_new=True))
    out["R_old"] = (subpolicy(f, "R"), dict(only_old=True))
    for k, val in [
        ("no_attention", {"D": "B"}),
        ("single_task", {"M": "B"}),
        ("din_aux", {"D": "DM"}),
    ]:
        out[k] = (f, dict(sub=val))
    out["plain_D"] = (subpolicy(f, "D"), dict(sub={"D": "B"}))
    out["plain_M"] = (subpolicy(f, "M"), dict(sub={"M": "B"}))
    out["solo_B"] = (lock["best_by_arm"]["M"]["policy"], dict(sub={"M": "B"}))
    out["solo_D_control"] = (lock["best_by_arm"]["D"]["policy"], dict(sub={"D": "B"}))
    out["solo_D_aux"] = (lock["best_by_arm"]["D"]["policy"], dict(sub={"D": "DM"}))
    return out


def contrasts():
    return [["RDMA", "RDMA".replace(k, "")] for k in "RDMA"] + [
        ["RDMA", "same_pool"],
        ["same_pool", "DMA"],
        ["RDMA", "no_attention"],
        ["RDMA", "single_task"],
        ["din_aux", "RDMA"],
        ["solo_M", "solo_B"],
        ["solo_D", "solo_D_control"],
        ["solo_D_aux", "solo_D"],
        ["R", "R_old"],
        ["D", "plain_D"],
        ["M", "plain_M"],
    ]


def assess(a):
    res = a.results
    digest = checksum(res / "policy.json")
    lock = load(res / "policy.json")
    assert load(a.models / "final/train.json")["days"] == [7, 6, 5, 4]
    assert lock["selected"] == next(e for e in load(res / "grid.json") if e["arm"] != "CT")
    configs = variants(lock)
    keys = list(configs)
    trial = lock["selected"]["arm"]
    j = keys.index(trial)
    assert configs[trial][0] == lock["selected"]["policy"]
    samples = []
    extra = {}
    for d in [3, 2, 1]:
        z = read_scores(a.paths, d)
        # Generate permutations before using held-out labels.
        y = z.pop("y")
        m = z.pop("m")
        assert (m[:, 0] == d).all() and (m[:, 5] > 0).all()
        assert (y.sum(1) <= m[:, 6]).all() and not y[~z["v"]].any()
        lists = []
        for k, (p, kw) in configs.items():
            top = ranked(z, p, **kw)[:, :10]
            assert np.all(take(z["v"], top).sum(1) == np.minimum(10, z["v"][:, :100].sum(1)))
            if not p["R"] or kw.get("only_old"):
                assert (top < 100).all()
            lists.append(top)
        best = lists[j]
        old = lists[0]
        t = np.stack([take(y, r) for r in lists], axis=1)
        extra[str(d)] = dict(
            proposed=int(z["v"][:, 100:].sum()),
            hits_proposed=int(y[:, 100:].sum()),
            selected=int(z["short"].sum()),
            hits_selected=int((z["short"] * y[:, 100:]).sum()),
            slots=int((best >= 100).sum()),
            new_hits=int((t[:, j] * (best >= 100)).sum()),
            changed_lists=int((best != old).any(1).sum()),
            changed_first=int((best[:, 0] != old[:, 0]).sum()),
            changed_sets=int((np.sort(best) != np.sort(old)).any(1).sum()),
        )
        info = np.column_stack(
            [z["q"][:, :2], (best >= 100).sum(1), (t[:, j] * (best >= 100)).sum(1)]
        ).astype("i4")
        samples.append((m[:, [0, 1, 3, 5, 6]], t, info, y[:, :100].sum(1), y.sum(1)))
        say(d, extra[str(d)])
    m, t, info, oldh, nh = [np.concatenate(k) for k in zip(*samples)]
    m[:, 2] = np.unique(m[:, 2], return_inverse=True)[1]
    b = (t * (1 << np.arange(10))).sum(-1).astype("u2")
    with np.load(HERE / "ct/results/per_query.npz") as z:
        assert np.array_equal(m, z["meta"]) and np.array_equal(z["hits100"], oldh)
        assert np.array_equal(b[:, 0], z["topbits"][:, list(z["keys"]).index("CT")])
    np.savez_compressed(
        res / "queries.npz",
        meta=m,
        topbits=b,
        keys=np.array(keys),
        prior_hits=oldh,
        expanded_hits=nh,
        info=info,
    )
    value = (t * D).sum(-1) / IDEAL_DCG[np.minimum(10, m[:, 3]), None]

    def metrics(s, ci):
        x = value[s]
        ids = m[s, 2]
        diff = x[:, j] - x[:, 0]
        row = dict(
            queries=len(ids),
            buyers=len(np.unique(ids)),
            up=int((diff > 0).sum()),
            down=int((diff < 0).sum()),
            variants={},
            contribution={},
        )
        for variant_index, k in enumerate(keys):
            row["variants"][k] = dict(
                ndcg=float(x[:, variant_index].mean()),
                gain=float((x[:, variant_index] - x[:, 0]).mean()),
                hits10=int(t[s, variant_index].sum()),
                hits1=int(t[s, variant_index, 0].sum()),
            )
        for u, v in contrasts():
            row["contribution"][u + "-" + v] = float(
                (x[:, keys.index(u)] - x[:, keys.index(v)]).mean()
            )
        if ci:
            row["ci95"] = boot(ids, diff)
        return row

    days = {}
    for d in [3, 2, 1, 0]:
        row = metrics(m[:, 0] == d if d else m[:, 0] > 0, True)
        days[str(d) if d else "all"] = row
        say(
            "result",
            d,
            {
                k: round(row["variants"][k]["ndcg"], 8)
                for k in ["CT", "R", "D", "M", "A", "RDMA", trial]
            },
            row["ci95"],
        )
    seg = {
        k: metrics(s, False)
        for k, s in [
            ("short", info[:, 0] <= 3),
            ("long", info[:, 0] > 3),
            ("outside", info[:, 1] > 0),
            ("local", info[:, 1] == 0),
        ]
    }
    dump(res / "metrics.json", dict(days=days, groups=seg, extra=extra, arms=configs))
    passed = all(days[str(d)]["variants"][trial]["gain"] > 0 for d in [3, 2, 1])
    assert digest == checksum(res / "policy.json")
    dec = dict(
        baseline="CT",
        promote=passed,
        challenger=trial,
        policy=lock["selected"]["policy"],
        selected=trial if passed else "CT",
        lock_hash=digest,
        checked_baseline=len(m),
        days=[3, 2, 1],
    )
    dump(res / "decision.json", dec)
    say("release", dec)


if __name__ == "__main__":
    assess(argparser().parse_args())
