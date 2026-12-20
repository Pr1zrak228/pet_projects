"""Score frozen arms in CT order, before loading any evaluation labels."""

from batch import Batch, argparser

import numpy as np
from make_scores import take
from scipy.special import logsumexp
from session_models import estimate
from transfer import load, say


def calc(args, d, heads):
    b = Batch(d, args)
    a, ct, pred, perm = b.ct()
    ix = take(b.ids, perm)
    v = take(b.v, perm)
    assert np.array_equal(ix[:, :100], a.ids)
    stage = "pilot" if d >= 4 else "final"
    folder = args.models / stage
    assert min(load(folder / "train.json")["days"]) > d
    raw = estimate(b, folder, heads) if heads else {}
    # Match log masses on the common pool before inserting any new IDs.
    # CT is always reproduced exactly when all weights are zero.
    out = dict(
        ct=ct,
        ids=ix,
        v=v,
        q=a.q[:, [0, 24, 25, 26, 29, 40, 41, 46]].copy(),
        cross=pred["C"],
        tower=pred["T"],
    )
    for name, x in raw.items():
        r = take(x, perm).astype("f8")
        shift = logsumexp(ct, axis=1) - logsumexp(np.where(a.v, r[:, :100], -np.inf), axis=1)
        out[name] = r + shift[:, None]
    if "R" in raw:
        # The Transformer selects at most 12 supplementary items from the sparse prefilter.
        erank = np.argsort(
            np.argsort(-np.where(v[:, 100:], out["R"][:, 100:], -np.inf), axis=1, kind="stable"),
            axis=1,
            kind="stable",
        )
        out["short"] = v[:, 100:] & (erank < 12)
    else:
        out["short"] = np.zeros((len(ix), 32), bool)
    out["meta"] = a.m[:, [0, 1, 2, 3, 4]]
    return out, perm


def precompute(args, d):
    out, perm = calc(args, d, ["B", "M", "D", "DM", "R"])
    b = Batch(d, args)
    y = take(b.targets(), perm)
    with np.load((args.matched if d in (4, 5) else args.cache) / f"data/scores{d}.npz") as z:
        assert np.array_equal(y[:, :100, 0], z["y"])
        m = z["m"]
    np.savez(args.paths / f"raw{d}.npz", **out, y=y[:, :, 0], m=m)
    say("scored", d, len(m))


def read_scores(folder, d):
    with np.load(folder / f"raw{d}.npz") as z:
        return {k: z[k] for k in z.files}


def gate(q, code):
    # Small policy class trained by a direct NDCG search. No per-item or per-user ID.
    local, away, favs, msgs, day, reg, sw, share = q.T
    if code == "0":
        return np.full((len(q), 1), 0.75)
    strength = float(code[1:])
    if code[0] == "N":
        # Reliability increases with the size of the external history.
        rel = np.minimum(1, np.log1p(away) / np.log(10))
    elif code[0] == "S":
        # Prefer external context for short local histories.
        rel = np.minimum(1, away / 4) * np.where(local <= 3, 1.0, 0.35 + 0.45 * share)
    else:
        assert code[0] == "F"
        # Three independently interpretable leaves: local only / weak / strong.
        rel = np.where((msgs + favs > 0) | (day >= 3), 1.0, 0.5)
    return np.where(away > 0, 0.75 + strength * rel, 0.0)[:, None]


def adjust(z, policy, sub=None, only_old=False, only_new=False):
    wc = gate(z["q"], policy["A"])
    ct = z["ct"]
    old = ct + (wc - 0.75) * z["cross"]
    # Keep the incumbent tower except when the gate falls back to SP.
    if policy["A"] != "0":
        old = np.where(wc > 0, old, old - 0.15 * z["tower"])
        empty = wc[:, 0] == 0
        old[empty, 0] = np.inf
    sub = sub or {}
    wr, wd, wm = [policy[k] for k in "RDM"]
    weights = [("R", 0 if only_new else wr), ("D", wd), ("M", wm)]
    alpha = 1 - sum(w for name, w in weights)
    assert alpha > 0.25
    if alpha != 1:
        old = old * alpha
    for name, w in weights:
        if w:
            old += w * z[sub.get(name, name)][:, :100]
    old = np.where(z["v"][:, :100], old, -np.inf)
    extra = np.full(z["short"].shape, -np.inf)
    if wr and not only_old:
        # Extra candidates have no legacy score. Use the retrieval head as their prior.
        new = (1 - wd - wm) * z["R"][:, 100:] - policy["cost"]
        if wd:
            new += wd * z[sub.get("D", "D")][:, 100:]
        if wm:
            new += wm * z[sub.get("M", "M")][:, 100:]
        extra = np.where(z["short"], new, -np.inf)
    return np.column_stack([old, extra])


def ranked(z, policy, **kw):
    raw = adjust(z, policy, **kw)
    assert not np.isnan(raw).any()
    return np.argsort(-raw, axis=1, kind="stable")


if __name__ == "__main__":
    p = argparser()
    p.add_argument("stage", choices=["pilot", "final"])
    a = p.parse_args()
    if a.stage == "final":
        assert (a.results / "policy.json").is_file()
        assert all(r["same"] for r in load(a.results / "audit.json").values())
    for d in [5, 4] if a.stage == "pilot" else [3, 2, 1]:
        precompute(a, d)
