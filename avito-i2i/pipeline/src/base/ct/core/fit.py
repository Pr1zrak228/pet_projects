"""Independent training on deterministic samples of positive-hit groups."""

import argparse
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool


def training_pool(files, names, head, threads):
    width = 2 + len(names)
    blocks = []
    for path in files:
        raw = np.memmap(path, mode="r", dtype=np.int32)
        off = 0
        while off < len(raw):
            day, gid, row, uid, anchor, total, known, n = map(int, raw[off : off + 8])
            off += 8
            assert day >= 2 and row == uid and n > 0
            blocks.append(((day, gid, uid), raw[off : off + n * width].reshape(n, width)))
            off += n * width
        assert off == len(raw)
    # Extraction order across worker threads is arbitrary.
    blocks.sort(key=lambda a: a[0])
    counts = np.fromiter((len(v) for _, v in blocks), dtype="i4")
    rows = np.concatenate([b[1] for b in blocks])
    del blocks, raw
    x = rows[:, 2:].view("f4")
    y = rows[:, 1].copy()
    assert y.max() == 1
    print("Training groups", len(counts), "rows", x.shape, "positives", y.sum(), flush=True)
    groups = np.repeat(np.arange(len(counts)), counts) if head else None
    return Pool(x, label=y, group_id=groups, feature_names=names, thread_count=threads)


def train(files, cache, target, head, threads):
    names = (cache / "features.txt").read_text().split()
    data = training_pool(files, names, head, threads)
    common = dict(
        depth=7,
        l2_leaf_reg=2.5,
        border_count=64,
        random_strength=0.35,
        allow_writing_files=False,
        thread_count=threads,
        verbose=50,
    )
    if head:
        model = CatBoostRanker(
            loss_function="QuerySoftMax",
            iterations=260,
            learning_rate=0.12,
            random_seed=173,
            **common,
        )
    else:
        model = CatBoostClassifier(
            loss_function="Logloss", iterations=420, learning_rate=0.09, random_seed=721, **common
        )
    model.fit(data)
    model.save_model(str(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("target", type=Path)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--head", action="store_true")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    train(args.files, args.cache, args.target, args.head, args.threads)
