"""Temporal snapshot. Fit on -7 and predict day -6, or reuse the bundled weights."""

from pipeline_config import log, options, read

from batch import Batch

import numpy as np
from session_models import estimate, train
from transfer import Day, fit_nn, fit_trees, predict


def early(a):
    fld = a.models / "early"
    if a.train:
        fld.mkdir(exist_ok=True, parents=True)
        fit_trees(a, fld, [7])
        fit_nn(a, fld, [7])
        a.heads = "M,R,D"
        train(a, "early")
    for file in ["train", "training"]:
        assert read(fld / (file + ".json"))["days"] == [7]
    assert read(fld / "trees.json")["cross"]["days"] == [7]
    day = Day(6, a)
    b = Batch(6, a)
    assert np.array_equal(day.ids, b.ids[:, :100])
    x = predict(day, fld, a, "CT")
    r = estimate(b, fld, ["R", "D", "M"])
    np.savez(a.features / "oof6.npz", **x, **r)
    log("Predicted -6 using only -7")


if __name__ == "__main__":
    p = options()
    p.add_argument("--train", action="store_true")
    early(p.parse_args())
