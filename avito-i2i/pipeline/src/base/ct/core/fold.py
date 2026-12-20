"""Produce historical base scores from a strictly earlier snapshot."""

import argparse
from pathlib import Path

import graph_fit
import numpy as np
from blockio import BASE, WIDTH, batches
from catboost import CatBoostClassifier, CatBoostRanker


def sample(root, day, threads):
    assert day in (10, 9, 8)
    graph_fit.sample(root, day, threads)
    # Reuse the base pool from the graph stream for the earlier CatBoost and MLP fits.
    with (root / f"data/{day}.bin").open("rb") as f, (root / f"early/{day}.seq").open("wb") as out:
        for ms, hist, rows in batches(f, 13):
            pos = 0
            for m, h in zip(ms, hist):
                d, gid, row, uid, anchor, total, known, n = m
                assert day == d
                r = rows[pos : pos + n]
                pos += n
                r = r[r[:, WIDTH].view("f4") == 1, :WIDTH]
                if not r[:, 1].any():
                    continue
                seed = np.random.default_rng([d, gid, uid & 0xFFFFFFFF, 918])
                idx = np.arange(len(r))
                keep = (
                    (r[:, 1] == 1)
                    | (idx < 6)
                    | (seed.random(len(r)) < np.where(idx < 64, 1 / 8, 1 / 36))
                )
                out.write(np.asarray([*m[:-1], int(keep.sum())], "i4").tobytes())
                out.write(h.tobytes())
                out.write(r[keep].tobytes())


def fit(root, threads):
    import torch

    from learn import load, train

    names = (root / "data/features.txt").read_text().split()
    files = [root / f"early/{d}.seq" for d in (10, 9, 8)]
    torch.set_num_threads(threads)
    data = load(files, names)
    train(data, "item2vec", root / "early")
    del data
    segments = []
    for f in files:
        with f.open("rb") as stream:
            for ms, _, rows in batches(stream):
                s = 0
                for m in ms:
                    assert m[0] in (10, 9, 8)
                    segments.append(((m[0], m[1], m[3]), rows[s : s + m[-1], : BASE + 2].copy()))
                    s += m[-1]
    segments.sort(key=lambda b: b[0])
    r = np.concatenate([r for _, r in segments])
    sizes = [len(r) for _, r in segments]
    groups = np.repeat(np.arange(len(sizes)), sizes)
    del segments
    from catboost import Pool

    for rank in (False, True):
        model = (CatBoostRanker if rank else CatBoostClassifier)(
            loss_function="QuerySoftMax" if rank else "Logloss",
            iterations=150 if rank else 240,
            learning_rate=0.125 if rank else 0.11,
            random_seed=173 if rank else 721,
            depth=7,
            border_count=64,
            l2_leaf_reg=2.5,
            random_strength=0.35,
            allow_writing_files=False,
            thread_count=threads,
            verbose=50,
        )
        model.fit(
            Pool(
                r[:, 2:].view("f4"),
                label=r[:, 1],
                group_id=groups if rank else None,
                feature_names=names,
                thread_count=threads,
            )
        )
        model.save_model(str(root / "early" / ("head.cbm" if rank else "model.cbm")))
    del r
    graph_fit.train(root, "RGHL", threads, days=(10, 9, 8))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--day", type=int)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    if a.day:
        sample(a.root, a.day, a.threads)
    else:
        fit(a.root, a.threads)
