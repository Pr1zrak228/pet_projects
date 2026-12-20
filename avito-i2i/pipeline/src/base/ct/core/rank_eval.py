"""Paired chronological evaluation, with a predefined decision on the pilot dates."""

import argparse
import json
from pathlib import Path

import numpy as np
from corrections import VARIANTS, adjustments, ordering, read, write
from make_scores import CFG, take

HERE = Path(__file__).resolve().parent
D = 1 / np.log2(np.arange(2, 12))
IDEAL_DCG = np.r_[0, D.cumsum()]


def perday(root, d, model, threads):
    q = read(root, d)
    m, y, v, s, x = [q[k] for k in ("m", "y", "v", "s", "x")]
    assert (m[:, 0] == d).all() and (m[:, 5] > 0).all()
    assert len(m) == len(set(map(tuple, m[:, [1, 3]])))
    assert np.all((y == 1) | (y == 0)) and not y[~v].any()
    assert (y.sum(1) <= m[:, 6]).all()
    b, delta, w = adjustments(model, s, v, x, d, threads)
    assert np.allclose(w.sum(1), 1) and np.isfinite(w).all()
    assert (w.std(0) > 1.0e-6).all()
    j = np.arange(100)
    labels = []
    for key in VARIANTS:
        order = ordering(b, delta, v, key)
        assert np.all(np.sort(order, axis=1) == j)
        if key == "B":
            assert (order == j).all()
        yy = take(y, order)
        assert (yy.sum(1) == y.sum(1)).all()
        labels.append(yy[:, :10])
    top = np.stack(labels, axis=1)
    y100 = y.sum(1)
    rec = y100 / m[:, 5]
    ndcg = (top * D).sum(-1) / IDEAL_DCG[np.minimum(10, m[:, 5]), None]
    detail = dict(
        weights_mean=w.mean(0).tolist(),
        weights_sd=w.std(0).tolist(),
        candidates=int(m[:, -1].sum()),
        eligible=int(v.sum()),
    )
    return m, top, y100, rec, ndcg, detail


def stat(uid, delta):
    _, index = np.unique(uid, return_inverse=True)
    by = np.bincount(index, weights=delta - delta.mean())
    se = np.linalg.norm(by) * np.sqrt(len(by) / max(1, len(by) - 1)) / len(uid)
    return dict(
        gain=float(delta.mean()),
        cluster_se=float(se),
        z=float(delta.mean() / max(se, 1.0e-14)),
        up=int((delta > 0).sum()),
        down=int((delta < 0).sum()),
    )


def summary(m, y, h, r, n):
    ids = m[:, 3]
    result = dict(
        queries=len(ids),
        buyers=len(np.unique(ids)),
        relevant=int(m[:, 5].sum()),
        hits100=int(h.sum()),
        recall100=float(r.mean()),
        variants={},
    )
    for j, code in enumerate(VARIANTS):
        result["variants"][code] = dict(
            ndcg10=float(n[:, j].mean()),
            hits10=int(y[:, j].sum()),
            hits1=int(y[:, j, 0].sum()),
            vs_B=stat(ids, n[:, j] - n[:, 0]),
            vs_SP=stat(ids, n[:, j] - n[:, VARIANTS.index("SP")]),
        )
    result["without_one"] = {
        k: stat(ids, n[:, VARIANTS.index("SPRLA")] - n[:, VARIANTS.index("SPRLA".replace(k, ""))])
        for k in "PRLA"
    }
    result["pin_vs_unpinned"] = stat(ids, n[:, VARIANTS.index("SP")] - n[:, VARIANTS.index("S")])
    return result


def pilot_choice(data):
    options = []
    for key in VARIANTS:
        if not key.startswith("SP") or key == "SP":
            continue
        control = data["pooled"]["variants"][key]["vs_SP"]
        if control["z"] > 1.96 and all(
            day["variants"][key]["vs_SP"]["gain"] > 0 for day in data["days"].values()
        ):
            options.append((control["gain"], key))
    return max(options)[1] if options else "SP"


def decide(data, trial):
    def better(key, ctrl):
        return all(
            day["variants"][key]["ndcg10"] > day["variants"][ctrl]["ndcg10"]
            for day in data["days"].values()
        )

    assert data["same_recall_per_query"]
    if not better("SP", "B"):
        return "B"
    if trial != "SP" and better(trial, "SP") and better(trial, "B"):
        return trial
    return "SP"


def evaluate(root, out, stage, threads):
    pilot = stage == "pilot"
    days = CFG["pilot_eval" if pilot else "evaluate"]
    plan = CFG["pilot_train" if pilot else "fit"]
    folder = root / stage
    training = json.loads((folder / "training.json").read_text())
    assert training["days"] == plan and min(plan) > max(days)
    if not pilot:
        prev = json.loads((out / "pilot.json").read_text())
        trial = prev["frozen_challenger"]
        assert trial == pilot_choice(prev)
    data = dict(training=training, days={}, same_recall_per_query=True)
    arr = []
    for d in days:
        m, y, h, r, n, extra = perday(root, d, folder, threads)
        rec = summary(m, y, h, r, n)
        rec.update(extra)
        data["days"][str(d)] = rec
        arr.append((m, y, h, r, n))
        print(
            -d, len(m), {k: round(v["ndcg10"], 7) for k, v in rec["variants"].items()}, flush=True
        )
    m, y, h, r, n = [np.concatenate(values) for values in zip(*arr)]
    data["pooled"] = summary(m, y, h, r, n)
    anon = m[:, [0, 1, 3, 5, 6]].copy()
    anon[:, 2] = np.unique(anon[:, 2], return_inverse=True)[1]
    if pilot:
        data["frozen_challenger"] = pilot_choice(data)
        print("Frozen for evaluation:", data["frozen_challenger"], flush=True)
    else:
        with np.load(HERE / "control/deployed.npz") as z:
            assert np.array_equal(z["meta"], anon)
            prior = z["graph_retrieval"]
        assert np.array_equal(prior[:, 1:], np.column_stack((r, h, y[:, 0].sum(1))))
        np.testing.assert_allclose(prior[:, 0], n[:, 0], rtol=0, atol=2.0e-15)
        data["matched_deployed_queries"] = len(anon)
        data["frozen_challenger"] = trial
        data["selected"] = decide(data, trial)
        data["passed_metrics"] = data["selected"] != "B"
        print("Selected", data["selected"], flush=True)
    np.savez_compressed(
        out / (stage + "_queries.npz"),
        meta=anon,
        keys=np.array(VARIANTS),
        topbits=np.sum(y * (1 << np.arange(10)), axis=-1).astype("u2"),
        hits100=h.astype("u1"),
    )
    write(out / (stage + ".json"), data)


def confirm(root, out):
    info = json.loads((out / "final.json").read_text())
    pilot = json.loads((out / "pilot.json").read_text())
    assert info["frozen_challenger"] == pilot_choice(pilot)
    assert info["selected"] == decide(info, info["frozen_challenger"])
    checks = []
    for d in CFG["fit"] + CFG["evaluate"]:
        audit = json.loads((out / f"audit{d}.json").read_text())
        m = np.load(root / f"data/scores{d}.npz")["m"]
        assert audit["cutoff_seconds"] == -86400 * d and audit["queries"] == len(m)
        assert audit["changed_queries"] == 0 and audit["candidate_rows"] == m[:, -1].sum()
        checks.append(audit)
    write(
        out / "decision.json",
        dict(
            selected=info["selected"],
            promote=info["passed_metrics"],
            checked_rows=sum(a["candidate_rows"] for a in checks),
            checked_queries=sum(a["queries"] for a in checks),
            changed_queries=sum(a["changed_queries"] for a in checks),
            audited_days=CFG["fit"] + CFG["evaluate"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("stage", choices=["pilot", "final", "confirm"])
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    if a.stage == "confirm":
        confirm(a.root, a.out)
    else:
        evaluate(a.root, a.out, a.stage, a.threads)
