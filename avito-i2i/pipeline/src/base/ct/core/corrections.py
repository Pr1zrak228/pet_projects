"""Top-30 residual, LambdaRank and query-conditioned convex weights."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

if sys.platform == "darwin":
    import torch  # noqa: F401 - load OpenMP before LightGBM on macOS
from graph_score import scale
from make_scores import CFG, FIELDS, K, rank, take
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp, softmax


# S = original pairwise specialist. P = pin first. R/L/A are independent.
def subsets(letters):
    return ["".join(c) for i in range(len(letters) + 1) for c in combinations(letters, i)]


VARIANTS = ["B"] + subsets("RLA")[1:] + ["S" + x for x in subsets("PRLA")]


def old(s, day):
    nn, cat, head = s[:, :, 0], s[:, :, 1], s[:, :, 2]
    if day in (0, 1):
        return 0.35 * (0.375 * cat + 0.625 * head) + 0.65 * nn
    return 0.5 * (0.5 * cat + 0.5 * head) + 0.5 * nn


def read(root, d):
    with np.load(root / f"data/scores{d}.npz") as z:
        return {k: z[k] for k in z.files}


def write(file, info):
    file.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")


def center(a, mask):
    return a - (a * mask).sum(1, keepdims=True) / mask.sum(1, keepdims=True).clip(1)


def prior(day):
    return np.array([0.65, 0.13125, 0.21875] if day in (0, 1) else [0.5, 0.25, 0.25])


def design(s, v, x, day):
    # No labels, target counts, identifiers or graph signals are inputs here.
    u = s[:, :K, :3]
    b = old(s, day)[:, :K]
    ok = v[:, :K]
    add = [center(b, ok), b - b[:, 0:1], b - b[:, 9:10]]
    tops = []
    for j in range(3):
        a = u[:, :, j]
        o = rank(a, ok)
        tops.append(o[:, 0])
        add.extend([center(a - b, ok), a - take(a, o[:, :1]), np.argsort(o, axis=1)])
    X = np.concatenate([x, np.stack(add, axis=-1).astype("f4")], axis=-1)

    def f(key):
        return x[:, 0, FIELDS.index(key)].astype("f8")

    history = [
        np.log1p(f(k).clip(0))
        for k in (
            "user_items",
            "user_favs",
            "user_msgs",
            "anchor_age",
            "latest_session_size",
            "total_sessions",
        )
    ]
    agreement = [tops[i] == tops[j] for i, j in [(0, 1), (0, 2), (1, 2)]]
    F = np.column_stack(
        history
        + [
            f("user_rep"),
            f("user_delayed"),
            f("own"),
            f("own_fav"),
            b[:, 0] - b[:, 1],
            b[:, 0] - b[:, 9],
            *agreement,
        ]
    )
    assert np.isfinite(F).all() and np.isfinite(X).all()
    return X, F


def context(F, mu, sd):
    return np.column_stack([np.ones(len(F)), ((F - mu) / sd).clip(-4, 4)])


def learn_mixture(u, f, v, y):
    # Minimize query cross-entropy over positive groups, with L2 shrinkage
    # towards log weights of the chronological baseline.
    rows = (y.sum(1) > 0) & (v.sum(1) > 1)
    f, u, v, y = f[rows], u[rows], v[rows], y[rows]
    mu = f.mean(0)
    sd = f.std(0).clip(0.10)
    f = context(f, mu, sd)
    target = y / y.sum(1, keepdims=True)
    n = len(y)

    def objective(theta):
        w = softmax(f @ theta.reshape(-1, 3) + np.log(prior(7)), axis=1)
        z = np.einsum("nki,ni->nk", u, w)
        z = np.where(v, z, -1000.0)
        loss = (logsumexp(z, axis=1) - (z * target).sum(1)).mean()
        g = np.einsum("nki,nk->ni", u, softmax(z, axis=1) - target)
        grad = f.T @ (w * (g - (w * g).sum(1, keepdims=True))) / n
        reg = 0.003
        return float(loss + reg * 0.5 * (theta @ theta)), grad.ravel() + reg * theta

    result = minimize(
        objective,
        np.zeros(3 * f.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 120, "ftol": 1.0e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return dict(
        mu=mu.tolist(),
        sd=sd.tolist(),
        coef=result.x.reshape(-1, 3).tolist(),
        groups=int(n),
        loss=float(result.fun),
        iterations=int(result.nit),
    )


def fit(root, folder, days, threads):
    import lightgbm as lgb

    folder.mkdir(exist_ok=True, parents=True)
    assert list(days) in (CFG["pilot_train"], CFG["fit"])
    records = []
    for d in days:
        a = read(root, d)
        assert (a["m"][:, 0] == d).all() and 4 <= d <= 7
        X, F = design(a["s"], a["v"], a["x"], d)
        records.append((X, F, a["s"][:, :K, :3].copy(), a["v"][:, :K].copy(), a["y"][:, :K].copy()))
        del a, X, F
    X, F, u, v, y = [np.concatenate(r) for r in zip(*records)]
    del records
    assert not y[~v].any()
    mixture = learn_mixture(u, F, v, y)
    write(folder / "adaptive.json", mixture)
    # Use incumbent as a frozen offset. The per-query normalizer and the
    # global fitted bias are constants within the list, hence disappear in ranking.
    b = old(u, 7)
    offset = b - logsumexp(np.where(v, b, -1000.0), axis=1, keepdims=True)
    p = offset[v]
    bias = brentq(
        lambda z, offset=p, positives=int(y.sum()): expit(offset + z).sum() - positives, -20.0, 20.0
    )
    summary = dict(
        days=days,
        queries=len(v),
        candidates=int(v.sum()),
        hits=int(y.sum()),
        n_features=X.shape[-1],
        init_bias=bias,
        adaptive_groups=mixture["groups"],
    )
    common = dict(
        metric="None",
        max_bin=63,
        learning_rate=0.055,
        num_threads=threads,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
        feature_fraction=0.84,
        seed=928,
        lambda_l2=8.0,
        min_data_in_leaf=200,
        num_leaves=12,
    )
    data = lgb.Dataset(X[v], label=y[v], init_score=p + bias)
    model = lgb.train(
        dict(common, objective="binary", boost_from_average=False), data, num_boost_round=60
    )
    model.save_model(str(folder / "residual.txt"))
    del data, model
    n = v.sum(axis=1)
    keep = (y.sum(1) > 0) & (n > y.sum(1))
    mask = v & keep[:, None]
    data = lgb.Dataset(X[mask], label=y[mask], group=n[keep].astype("i4"))
    params = dict(
        common,
        objective="lambdarank",
        lambdarank_truncation_level=10,
        lambdarank_norm=True,
        label_gain=[0, 1],
    )
    model = lgb.train(params, data, num_boost_round=85)
    model.save_model(str(folder / "lambda.txt"))
    summary.update(lambda_queries=int(keep.sum()), lambda_rows=int(mask.sum()))
    write(folder / "training.json", summary)
    print("Trained", summary, flush=True)


def adjustments(folder, s, v, x, day, threads, need="SRLA"):
    b = old(s, day)
    assert np.all(((b[:, 1:] <= b[:, :-1]) | ~v[:, 1:]))
    deltas = {}
    # Pinning is applied to positions only, after all score updates.
    if "S" in need:
        e = s[:, :, 3]
        deltas["S"] = CFG["specialist"] * (e * scale(b, v) / scale(e, v) - b)
    if not any(k in need for k in "RLA"):
        return b, deltas, None
    X, F = design(s, v, x, day)
    ok = v[:, :K]
    top = b[:, :K]
    weights = None
    if "A" in need:
        model = json.loads((folder / "adaptive.json").read_text())
        f = context(F, model["mu"], model["sd"])
        weights = softmax(f @ model["coef"] + np.log(prior(day)), axis=1)
        pred = np.einsum("nki,ni->nk", s[:, :K, :3], weights)
        deltas["A"] = CFG["adaptive"] * center(pred - top, ok)
    for key, name in [("R", "residual"), ("L", "lambda")]:
        if key not in need:
            continue
        import lightgbm as lgb

        tree = lgb.Booster(model_file=str(folder / (name + ".txt")))
        raw = np.zeros_like(top)
        if ok.any():
            raw[ok] = tree.predict(X[ok], raw_score=True, num_threads=threads)
        if key == "R":
            # LightGBM predicts only the learned correction, excluding init_score.
            deltas[key] = CFG[name] * center(raw, ok)
        else:
            deltas[key] = CFG[name] * (
                center(raw, ok) * scale(top, ok) / scale(raw, ok) - center(top, ok)
            )
    return b, deltas, weights


def ordering(b, deltas, v, code):
    score = b.copy()
    for key in code:
        if key in "BP":
            continue
        update = deltas[key]
        score[:, : update.shape[1]] += update
    assert np.isfinite(score).all()
    if "P" in code:
        score[:, 0] = np.inf
    order = rank(score, v)
    assert np.array_equal(take(v, order), v)
    if "P" in code:
        assert (order[:, 0] == 0).all()
    return order


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=["pilot", "final"])
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    fit(a.root, a.root / a.stage, CFG["pilot_train" if a.stage == "pilot" else "fit"], a.threads)
