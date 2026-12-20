"""Assemble chronological first-level predictions for learning and inference."""

import argparse

import torch

from pipeline_config import ROOT, log, options, pick, read

from batch import Batch

import numpy as np
from scipy.special import logsumexp
from scoring import adjust, calc
from select_policy import score
from transfer import Day

from market_index import Markets, folders

L = 132


@torch.no_grad()
def inputs(a, d):
    b = Batch(d, a)
    if d == 0:
        prior_args = argparse.Namespace(**vars(a))
        prior_args.models = ROOT / "base/models"
        raw, _ = calc(prior_args, 0, ["D", "M", "R"])
    elif d == 6:
        with np.load(a.features / "oof6.npz") as f:
            raw = {s: f[s] for s in ("M", "R", "D")}
            raw.update(cross=f["C"], tower=f["T"], ids=b.ids, v=b.v)
        raw["q"] = b.q[:, [0, 24, 25, 26, 29, 40, 41, 46]].copy()
    else:
        with np.load(a.paths / f"raw{d}.npz") as f:
            raw = {
                k: f[k] for k in ("M", "R", "D", "cross", "tower", "ct", "q", "ids", "v", "short")
            }
    assert (b.v == raw["v"]).all()
    src = np.where(b.v, b.ids.astype("i8"), 2**32)
    dst = np.where(b.v, raw["ids"].astype("i8"), 2**32)
    perm = pick(src.argsort(kind="stable"), dst.argsort(kind="stable").argsort(kind="stable"))
    assert np.array_equal(pick(src, perm), dst)
    if d >= 4:
        # Earlier folds use a simple proxy: no C/T or sequence weights selected on -5/-4.
        # Raw heads are out of time. Constant shifts in saved logits cancel below.
        upstream = Day(d, a)
        assert np.array_equal(upstream.ids, raw["ids"][:, :100])
        raw["ct"] = score(
            upstream.sp,
            upstream.v,
            {"C": raw["cross"], "T": raw["tower"]},
            {"C": 1.0, "T": 0.20},
            0.20,
        )
        for k in ("R", "D", "M"):
            v = raw[k].astype("f8")
            raw[k] = (
                v
                + (
                    logsumexp(raw["ct"], axis=1)
                    - logsumexp(np.where(upstream.v, v[:, :100], -np.inf), axis=1)
                )[:, None]
            )
        er = np.where(b.v[:, 100:], raw["R"][:, 100:], -np.inf)
        raw["short"] = b.v[:, 100:] & ((-er).argsort(kind="stable").argsort(kind="stable") < 12)
        policy = dict(A="0", R=0.10, D=0.20, M=0.10, cost=0.5)
        del upstream
    else:
        policy = read(ROOT / "base/results/decision.json")["policy"]
    s = adjust(raw, policy)
    protected = np.isposinf(s[:, 0])
    s[protected, 0] = np.maximum(raw["ct"][protected, 0], np.max(s[protected, 1:], 1) + 0.25)
    legal = np.isfinite(s)
    assert np.all(legal.sum(1) > 0)
    prior = s - logsumexp(s, axis=1, keepdims=True)
    zpath = (a.matched if d in [5, 4] else a.cache) / f"data/scores{d}.npz"
    with np.load(zpath) as f:
        legacy = f["s"]
        assert np.array_equal(f["ids"], raw["ids"][:, :100])
        meta = f["m"][:, :5]
    for k in ["R", "M", "D"]:
        raw[k] -= logsumexp(np.where(legal, raw[k], -np.inf), axis=1, keepdims=True)
    raw["ct"] = np.where(
        legal[:, :100], raw["ct"] - logsumexp(raw["ct"], axis=1, keepdims=True), -16.0
    )
    legacy = legacy - logsumexp(
        np.where(b.v[:, :100, None], legacy, -np.inf), axis=1, keepdims=True
    )
    # Negative infinity marks ineligible rows, replaced by sentinel only after masking.
    net = np.stack([raw[k] for k in ["R", "M", "D"]], axis=2)
    aux = np.concatenate(
        [legacy, raw["ct"][:, :, None], raw["cross"][:, :, None], raw["tower"][:, :, None]], axis=-1
    )
    np.savez(
        a.features / f"base{d}.npz",
        meta=meta,
        ids=raw["ids"],
        prior=np.where(legal, prior, -30.0),
        ok=legal,
        net=net.astype("f4"),
        aux=aux.astype("f4"),
        perm=perm.astype("i2"),
        fixed=protected,
    )
    log("features", d, len(meta), int(legal.sum()), int(protected.sum()))


def labels(a, d):
    # This pass is independent of retrieval and feature construction.
    assert d > 0
    market = Markets(a, d)
    goals, known = market.read_labels()
    with np.load(a.features / f"base{d}.npz") as f:
        pos = f["perm"]
        valid = f["ok"]
        ids = f["ids"]
    old = pick(market.b.targets()[:, :, 0], pos)
    with np.load(a.features / f"catalog_scores{d}.npz") as c:
        assert np.array_equal(pick(c["ids"][:, :L], pos), ids)
        extra = c["ids"][:, L:]
        mask = c["ok"][:, L:]
    y = np.zeros((len(old), L + 16), "i1")
    for i, g in enumerate(goals):
        y[i, :L] = [v in g for v in ids[i]]
        y[i, L:] = [v in g for v in extra[i]]
    y[:, L:] *= mask
    y[:, :L] *= pick(market.b.v, pos)
    assert np.array_equal(y[:, :L], old)
    assert np.all(y.sum(1) <= known)
    y[:, :L] *= valid
    tot = np.array(list(map(len, goals)))
    np.savez(a.features / f"goals{d}.npz", total=tot, y=y)
    log("labels", d, int(y[:, :L].sum()), int(y[:, L:].sum()))


if __name__ == "__main__":
    p = folders(options())
    p.add_argument("action", choices=["base", "labels"])
    p.add_argument("days", nargs="+", type=int)
    a = p.parse_args()
    for d in a.days:
        (inputs if a.action == "base" else labels)(a, d)
