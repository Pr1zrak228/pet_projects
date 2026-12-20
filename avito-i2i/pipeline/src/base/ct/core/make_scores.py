"""Freeze the graph top 100. Store small candidate tensors in baseline order."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if sys.platform == "darwin":
    import torch  # noqa: F401 - load OpenMP before LightGBM on macOS
from blockio import BASE, WIDTH, batches
from catboost import CatBoostRanker
from focus_fit import MORE
from graph_score import Scorer, incumbent, pack, scale

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "rank_plan.json").read_text())
K = CFG["top"]
FIELDS = """own own_n own_fav own_age own_fav_age own_span own_gap own_maxgap
own_to_anchor own_to_msg own_sessions own_dwell own_rank own_fav_rank
same_loc loc_usershare loc_msg loc_fav loc_age loc_contact_rate
users messages first_age last_age last_msg u1 m1 cr fr popularity
norm_anchor co_all sim co_msg co_fav knn knn_msg session_path contact_graph
anchor_age anchor_gap user_items user_msgs user_favs user_rep user_first
user_delayed user_fav_msg user_long latest_session_size total_sessions
contact_after_fav fast_contacts delayed_contacts fresh_prop contacts_2h
attention_share pause_rank age_last_seen since_prior_contact
conversion_others silence_other last_6h_conversion""".split()


def take(a, i):
    return a[np.arange(len(a))[:, None], i]


def rank(s, v):
    return np.argsort(-np.where(v, s, -np.inf), axis=1, kind="stable")


def pad(a, n):
    b = np.zeros((len(a), n, *a.shape[2:]), a.dtype)
    b[:, : a.shape[1]] = a
    return b


class Snapshot:
    def __init__(self, root, day, threads):
        self.threads = threads
        self.day = day
        # Earlier snapshot uses the same loader as the day -3 release but
        # its four files all come from the trimmed historical training fold.
        fold = day >= 4
        src = root / "fold" if fold else root
        self.base = Scorer(src, 3 if fold else day, ["RGHL"], threads)
        self.head = CatBoostRanker().load_model(str(src / "head/errors.cbm"))
        names = self.base.gate.feature_names_ + MORE
        assert names == self.head.feature_names_
        self.cols = [names.index(k) for k in FIELDS]

    def batch(self, meta, hist, r):
        m, a, idx = pack(meta, self.base.predict(meta, hist, r[:, : WIDTH + 13]))
        assert (m[:, 0] == self.day).all()
        orig = a[:, :, 1] == 1
        mlp, base = incumbent(a, self.day)
        g = a[:, :, 5]
        w = CFG["gate"]
        retrieval = (1 - w) * mlp + w * (g / scale(g, orig)) * scale(mlp, orig)
        top = rank(retrieval, a[:, :, 1] > 0)[:, :100]
        mask = take(a[:, :, 1], top) > 0
        baseline = take(base, top)
        i = take(top, rank(baseline, mask))
        valid = take(a[:, :, 1], i) > 0
        rows = take(idx, i)
        z = rows[valid]
        x = np.column_stack((r[z, 2 : BASE + 2], r[z, WIDTH + 13 :])).view("f4")
        assert x.shape[1] == BASE + 48 and np.isfinite(x).all()
        expert = np.zeros(valid.shape)
        if len(x):
            expert[valid] = self.head.predict(x, thread_count=self.threads)
        logits = np.concatenate([take(a[:, :, 2:5], i), expert[:, :, None]], axis=2)
        logits[~valid] = 0
        features = np.zeros((*valid.shape, len(self.cols)), "f4")
        features[valid] = x[:, self.cols]
        # Labels and identifiers are kept apart, only for evaluation and output.
        ids = np.zeros(valid.shape, "i4")
        ids[valid] = r[z, 0]
        labels = np.zeros(valid.shape, "i1")
        labels[valid] = r[z, 1]
        return dict(
            m=m,
            s=pad(logits, 100),
            v=pad(valid, 100),
            x=pad(features[:, :K], K),
            y=pad(labels, 100),
            ids=pad(ids, 100),
        )


def collect(root, d, threads, stream, save):
    start = time.monotonic()
    model = Snapshot(root, d, threads)
    arrays = []
    n = 0
    for meta, hist, r in batches(stream, 61):
        a = model.batch(meta, hist, r)
        arrays.append(a)
        n += len(meta)
        if n // 3000 != (n - len(meta)) // 3000:
            print("cut", d, "processed", n, round(time.monotonic() - start, 2), flush=True)
    assert model.base.gate.feature_names_ == (root / "data/features.txt").read_text().split()
    m = np.concatenate([a["m"] for a in arrays])
    order = np.lexsort((m[:, 3], m[:, 1])) if d else np.argsort(m[:, 2])
    if d:
        assert np.all(m[:, 5] > 0)
    else:
        assert np.array_equal(m[order, 2], np.arange(len(m)))
    out = {k: np.concatenate([a[k] for a in arrays])[order] for k in arrays[0]}
    assert np.all(out["y"].sum(1) <= out["m"][:, 5])
    assert np.all(out["v"].sum(1) == np.minimum(100, out["m"][:, -1]))
    np.savez(save, **out)
    print("Stored", d, n, round(time.monotonic() - start, 2), flush=True)


def generate(root, d, threads, live=False):
    save = root / f"data/scores{d}.npz"
    if live or d == 0:
        cmd = list(
            map(
                str,
                [
                    (root / "cache/focus").resolve(),
                    root / "cache/partitions",
                    root / "data",
                    d,
                    d,
                    d,
                    threads,
                ],
            )
        )
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            collect(root, d, threads, proc.stdout, save)
            if proc.wait():
                raise RuntimeError("Extraction failed")
    else:
        with (root / f"data/{d}.bin").open("rb") as f:
            collect(root, d, threads, f, save)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("day", type=int, choices=range(8))
    p.add_argument("--live", action="store_true")
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    generate(args.root, args.day, args.threads, args.live)
