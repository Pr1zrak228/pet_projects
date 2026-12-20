"""Combine fixed RDMA log probabilities with fold-specific residual scores."""

from pipeline_config import log, options, read

import numpy as np

import repeat_explore
import train_rankers
from rank_features import Frame, L


def predict_heads(a, d):
    # The three holdouts and the submission share the same frozen checkpoint.
    stage = max(d, 3)
    f = Frame(a, d)
    f.catalog()
    assert min(read(a.models / f"catalog{max(4, d + 1)}.json")["train_days"]) > d
    heads = (
        "SNULF"
        if d
        else "".join(k for k in "SNFL" if read(a.results / "decision.json")["weights"][k])
    )
    pred = train_rankers.estimate(a, stage, f, heads)
    pred["R"], pred["G"] = repeat_explore.predict(a, stage, f)
    assert all(np.isfinite(w).all() for w in pred.values())
    return dict(**pred, ids=f.ids, v=f.ok, p=f.base, q=f.q[:, [0, 24]], meta=f.meta, seen=f.vis)


def key(pol):
    return "".join(k for k in "RSFN" if pol[k] != 0 or (k == "N" and pol["L"] != 0)) or "base"


def score(z, w, ctrl=""):
    # Extra candidates have no legacy logit. Their standalone calibration is
    # the F model, with a constant intercept also tuned on early data.
    s = z["p"].copy()
    if w["R"]:
        x = z["R"]
        if ctrl == "gate":
            x = z["G"]
        if ctrl == "experts":
            x = x - z["G"]
        s += w["R"] * x.astype("f8")
    if w["S"]:
        s += w["S"] * z["S"].astype("f8")
    if w["F"] and ctrl != "extra_only":
        s += w["F"] * z["F"][:, :L].astype("f8")
    if w["N"] and ctrl != "lambda_only":
        s += w["N"] * z["U" if ctrl == "binary" else "N"].astype("f8")
    if w["L"] and ctrl not in ("binary", "norm_only"):
        s += w["L"] * z["L"].astype("f8")
    extra = np.full((len(s), 16), -np.inf)
    if w["F"] and ctrl != "old_only":
        extra = -7.0 + z["F"][:, L:].astype("f8") + w["bonus"]
    return np.where(z["v"], np.column_stack([s, extra]), -np.inf)


def order(z, w, ctrl=""):
    # Keep the previous candidate order on ties, including scores at rank ten.
    return np.argsort(-score(z, w, ctrl), axis=1, kind="stable")[:, :10]


if __name__ == "__main__":
    p = options()
    p.add_argument("days", nargs="+", type=int)
    a = p.parse_args()
    for d in a.days:
        if d < 4:
            assert (a.results / "lock.json").is_file()
        pred = predict_heads(a, d)
        np.savez(a.features / f"pred{d}.npz", **pred)
        log(
            "evaluated heads",
            d,
            {
                k: np.round(np.quantile(pred[k], [0.01, 0.5, 0.99]), 3).tolist()
                for k in "RSFNUL"
                if k in pred
            },
        )
        del pred
