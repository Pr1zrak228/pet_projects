"""Pairwise reranking. Teacher ordering is only used to construct training pairs."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool

HERE = Path(__file__).resolve().parent
BASE = 205
EXTRA = 48
WIDTH = 2 + BASE + EXTRA + 1
MORE = """last_order_loc last_favorite_loc age_loc_msg age_loc_fav loc_exposure loc_interest
loc_attention loc_msg_share loc_fav_share loc_contact_rate loc_fav_rate
abs_order_pop abs_order_volume abs_order_age order_pop order_volume order_age
contact_after_fav fast_contacts delayed_contacts active_prop fresh_prop exposure_2h
contacts_2h favs_2h active_2h attention_share views_relative dwell_rank pause_rank
view_order newer_contacts newer_favs neighbors_120 neighbors_900 contacts_near favs_near
age_first_seen age_last_seen since_prior_contact conversion_others fav_others dwell_others
contact_active silence_other silence_recent last_30m_conversion last_6h_conversion""".split()
assert len(MORE) == EXTRA
DISCOUNT = np.r_[1.0 / np.log2(np.arange(2, 12)), np.zeros(90)]
IDEAL = np.r_[0, np.cumsum(DISCOUNT[:10])]


def load(rawfile, threads, teacher=HERE / "frozen/teacher.cbm"):
    raw = np.memmap(rawfile, mode="r", dtype="i4")
    offset = 0
    idx = []
    while offset < len(raw):
        d, gid, row, uid, anchor, total, known, n = map(int, raw[offset : offset + 8])
        assert 4 <= d <= 10 and 0 < n <= 100 and total >= known and row == uid
        offset += 8
        idx.append((d, gid, uid, total, offset, n))
        offset += n * WIDTH
    assert offset == len(raw)
    idx.sort()
    # At most ten teacher-head negatives and eight from the remaining tail.
    # Pairs and rows are identical in both fits. Only their importance differs.
    X = np.empty((sum(min(n, 18) for *_, n in idx) + 100000, BASE + EXTRA), "f4")
    Y = np.empty(len(X), "i4")
    sizes = []
    pairs = []
    ww = []
    pos = 0
    info = {
        str(d): dict(
            queries=0,
            positives=0,
            missed=0,
            negative_top10=0,
            groups_with_inversions=0,
            inversions=0,
        )
        for d in range(4, 11)
    }
    sample = []
    preds = []
    for d, gid, uid, total, off, n in idx:
        r = raw[off : off + n * WIDTH].reshape(n, WIDTH)
        rank_scores = r[:, -1].view("f4")
        assert np.all(rank_scores[1:] <= rank_scores[:-1])
        y = r[:, 1]
        positive = np.flatnonzero(y)
        assert len(positive)
        neg = np.flatnonzero(y == 0)
        if not len(neg):
            continue
        hard = neg[neg < 10]
        tail = neg[neg >= 10]
        if len(tail) > 8:
            rng = np.random.default_rng([5842, d, gid, uid & 0xFFFFFFFF])
            keep = np.r_[hard, np.sort(rng.choice(tail, size=8, replace=False))]
        else:
            keep = neg
        chosen = np.r_[positive, keep]
        size = len(chosen)
        z = r[chosen, 2:-1].view("f4")
        X[pos : pos + size] = z
        Y[pos : pos + size] = y[chosen]
        if len(sizes) % 113 == 0:
            sample.append(z[:, :BASE])
            preds.append(rank_scores[chosen])
        p = np.repeat(positive, len(keep))
        j = np.tile(keep, len(positive))
        pair_index = np.arange(len(p))
        pairs.append(
            np.column_stack(
                (pos + pair_index // len(keep), pos + len(positive) + pair_index % len(keep))
            )
        )
        before = (j < p) & (j < 10)
        inv = np.where(j < 10, 1.0, max(1.0, len(tail) / 8.0))
        # The gain of swapping the two positions at k=10. A small floor
        # keeps tail pairs represented. Upweight first-page inversions.
        cost = np.abs(DISCOUNT[p] - DISCOUNT[j]) / IDEAL[min(10, total)]
        focused = inv * (0.025 + cost) * (1.0 + 0.35 * before)
        ww.append(np.column_stack((inv / inv.sum(), focused / focused.sum())))
        stats = info[str(d)]
        stats["queries"] += 1
        stats["positives"] += len(positive)
        stats["missed"] += int((positive >= 10).sum())
        stats["negative_top10"] += len(hard)
        stats["groups_with_inversions"] += int(before.any())
        stats["inversions"] += int(before.sum())
        pos += size
        sizes.append(size)
    cb = CatBoostClassifier().load_model(str(teacher))
    assert cb.feature_names_ == (rawfile.parent / "features.txt").read_text().split()
    native = cb.predict(
        np.concatenate(sample), prediction_type="RawFormulaVal", thread_count=threads
    )
    error = np.abs(native - np.concatenate(preds)).max()
    assert error < 2.0e-5
    pairs = np.concatenate(pairs).astype("i4")
    ww = np.concatenate(ww).astype("f4")
    # Restore a mean weight of one for comparable regularization.
    ww *= len(ww) / len(sizes)
    summary = dict(
        by_day=info,
        groups=len(sizes),
        rows=pos,
        pairs=len(pairs),
        teacher_max_error=float(error),
        teacher_check_rows=len(native),
    )
    print(json.dumps(summary), flush=True)
    assert (Y[pairs[:, 0]] == 1).all() and (Y[pairs[:, 1]] == 0).all()
    assert np.isfinite(X[:pos]).all() and np.isfinite(ww).all()
    return (
        X[:pos],
        Y[:pos],
        np.repeat(np.arange(len(sizes)), sizes),
        pairs,
        ww,
        summary,
        cb.feature_names_ + MORE,
    )


def train(root, threads, teacher=HERE / "frozen/teacher.cbm"):
    start = monotonic()
    x, y, g, p, w, info, names = load(root / "data/mine.bin", threads, teacher)
    folder = root / "head"
    folder.mkdir(exist_ok=True)
    (folder / "training.json").write_text(json.dumps(info, indent=2) + "\n")
    print("Loaded", round(monotonic() - start, 2), flush=True)
    for kind, k in [("errors", 1), ("uniform", 0)]:
        data = Pool(
            x,
            label=y,
            group_id=g,
            pairs=p,
            pairs_weight=w[:, k],
            feature_names=names,
            thread_count=threads,
        )
        model = CatBoostRanker(
            loss_function="PairLogit",
            iterations=215,
            depth=6,
            border_count=48,
            learning_rate=0.105,
            l2_leaf_reg=3.0,
            random_strength=0.35,
            random_seed=411,
            thread_count=threads,
            allow_writing_files=False,
            verbose=50,
        )
        model.fit(data)
        model.save_model(str(folder / (kind + ".cbm")))
        del data
        print(kind, round(monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--teacher", type=Path, default=HERE / "frozen/teacher.cbm")
    a = p.parse_args()
    train(a.root, a.threads, a.teacher)
