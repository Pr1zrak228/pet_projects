"""Fit the stacker, catalog calibration and matched ranking losses on past folds."""

import gc

import torch  # noqa: F401 - load OpenMP before LightGBM on macOS

from pipeline_config import log, options, read, write

import lightgbm as lgb
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from rank_features import Frame, L, gety


def fit(a, stage, kind):
    days = list(range(6, stage, -1))
    folder = a.models / f"meta{stage}"
    folder.mkdir(exist_ok=True, parents=True)
    rec = []
    for d in days:
        f = Frame(a, d)
        y, ideal, _ = gety(a, d)
        ok = f.mask(kind)
        y = y[:, : ok.shape[1]]
        assert not y[~ok].any()
        rng = np.random.default_rng(898 + d)
        choose = ok[:, :L] & ((f.rank < 42) | (rng.random(f.rank.shape) < 0.17))
        if kind == "F":
            choose = np.column_stack([choose, ok[:, L:]])
        i, j = np.nonzero(choose)
        rec.append(
            (f.feature(kind, i, j), y[i, j], f.baseline(kind)[i, j], ideal[i], choose.sum(1))
        )
        del f
    x, y, prior, denom, sizes = [np.concatenate(v) for v in zip(*rec)]
    del rec
    gc.collect()
    assert np.isfinite(x).all() and np.isfinite(prior).all()
    params = dict(
        num_threads=a.threads,
        verbosity=-1,
        feature_fraction=0.82,
        max_bin=63,
        lambda_l2=10.0,
        num_leaves=10,
        min_data_in_leaf=180,
        learning_rate=0.048,
        deterministic=True,
        force_col_wise=True,
        boost_from_average=False,
        seed=129,
    )
    info = dict(days=days, rows=len(y), hits=int(y.sum()), cols=x.shape[1], heads={})
    for key in ["U", "N", "L"] if kind == "N" else [kind]:
        t = y / denom if key == "N" else y
        if key == "L":
            ds = lgb.Dataset(x, label=y, init_score=prior, group=sizes)
            kw = dict(
                objective="lambdarank",
                lambdarank_truncation_level=10,
                lambdarank_norm=True,
                label_gain=[0, 1],
            )
            bias = 0
        else:
            bias = brentq(lambda b, target=t.sum(): expit(prior + b).sum() - target, -20.0, 20.0)
            ds = lgb.Dataset(x, label=t, init_score=prior + bias)
            kw = dict(objective="cross_entropy" if key == "N" else "binary")
        model = lgb.train(dict(params, **kw), ds, num_boost_round=72 if key != "L" else 55)
        model.save_model(str(folder / f"{key}.txt"))
        info["heads"][key] = bias
        log(stage, key, len(y), int(y.sum()), x.shape[1], float(bias))
        del ds, model
        gc.collect()
    write(folder / f"{kind}.json", info)


def estimate(a, stage, f, heads):
    folder = a.models / f"meta{stage}"
    out = {}
    for kind in "SNF":
        keys = [k for k in heads if k == kind or (k in "UL" and kind == "N")]
        if not keys:
            continue
        assert min(read(folder / f"{kind}.json")["days"]) > f.d
        v = f.mask(kind)
        trees = {k: lgb.Booster(model_file=str(folder / f"{k}.txt")) for k in keys}
        for k in keys:
            out[k] = np.zeros(v.shape, "f4")
        ii, jj = np.nonzero(v)
        for start in range(0, len(ii), 130000):
            i = ii[start : start + 130000]
            j = jj[start : start + 130000]
            x = f.feature(kind, i, j)
            for k in keys:
                out[k][i, j] = trees[k].predict(x, raw_score=True, num_threads=a.threads)
    return out


if __name__ == "__main__":
    p = options()
    p.add_argument("--stages", type=int, nargs="+", default=[5, 4, 3])
    a = p.parse_args()
    for d in a.stages:
        for k in "SFN":
            fit(a, d, k)
