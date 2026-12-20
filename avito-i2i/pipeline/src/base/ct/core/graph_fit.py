"""Prefix teacher, matched random/hard negatives, and leave-one-out fits."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
from cascade import load_model, raw_score
from catboost import CatBoostClassifier, Pool

# A code identifies the active interventions. U is a uniform binary control.
VARIANTS = ("U", "HL", "GHL", "RHL", "RGL", "RGH", "RGHL")
AUX = ["pair" + str(j) for j in range(18)]
RP = ["rp", "rp_peer", "rp_anchor", "rp_recent", "rp_msg", "rp_best", "rp_cr"]
GC = ["gc", "gc_cos", "gc_anchor", "gc_anchor_cos", "gc_norm"]
FIELDS = """own own_n own_fav own_age own_view_age own_fav_age own_first own_span own_sessions
own_gap own_maxgap own_to_anchor own_to_msg own_v_to_f own_count_share own_inactive
same_loc top_loc loc_usershare loc_seen loc_msg loc_fav loc_age loc_share users views
favorites messages long_ratio multi_rate intensity first_age last_age last_msg last_fav
u7 m7 u1 f1 m1 u6h m6h u1h u6_per_1 cr cr7 cr1 fr popularity demand trend pop_rank local_rank
norm_anchor a_time a_next a_msg a_cos co_all sim best co_msg co_fav co_close co_next
co_recent knn knn_msg knn_fav knn_max overlap min_gap sim_share msg_share co_share
retrieval_score retrieval_rank anchor_users anchor_gap user_items user_favs user_msgs
user_lastmsg user_lastfav user1 market_size category own_rank own_fav_rank user_first
other_last second_last third_last delayed_cr fav_cr buyer_cr co_frac wunique wfreq wrecent
latest from_msg from_fav graph graph_rank own_prev own_attentive own_dwell dwell_per_view
which_session session_size session_gap latest_session_size latest_session_age total_sessions
new24 new3d new6 new1 half_hour msg_half_hour old_msg_24 avg_dwell new_growth
hours_since_expected silence_ratio second_gap near_pairs session_path session_msg session_recent
adjacent direct active_ratio shared_fav sequence_sim weighted_overlap jaccard max_jaccard
contact_graph fav_graph contact_next common_sources rel_sources match_score match_rank
hot_rank source_rank match_share graph_share relative_viewers""".split()
NAMES = FIELDS + AUX + RP + GC


def columns(code):
    return [
        i
        for i, n in enumerate(NAMES)
        if (n not in RP or "R" in code) and (n not in GC or "G" in code)
    ]


def sources(code):
    return 1 + 2 * ("R" in code) + 4 * ("G" in code)


def teacher(root, threads):
    path = root / "early"
    names = (path / "features.txt").read_text().split()
    width = 2 + len(names)
    data = np.memmap(path / "c.bin", mode="r", dtype="i4")
    off = 0
    blocks = []
    while off < len(data):
        day, gid, row, uid, anchor, total, known, n = map(int, data[off : off + 8])
        off += 8
        if 11 <= day <= 14:
            blocks.append(((day, gid, uid), data[off : off + n * width].reshape(n, width)))
        off += n * width
    assert off == len(data)
    blocks.sort(key=lambda x: x[0])
    a = np.concatenate([r for _, r in blocks])
    model = CatBoostClassifier(
        iterations=120,
        learning_rate=0.14,
        depth=6,
        l2_leaf_reg=3,
        random_seed=572,
        border_count=48,
        thread_count=threads,
        verbose=60,
        allow_writing_files=False,
    )
    print("Teacher -14 to -11", len(blocks), len(a), flush=True)
    model.fit(Pool(a[:, 2:].view("f4"), label=a[:, 1], feature_names=names, thread_count=threads))
    model.save_model(str(root / "teacher.cbm"))


def draw(source, y, score, seed):
    # Columns = sample weights, zero means absent. Same number of original
    # negatives per query in both arms. Total negative weight is also matched.
    rng = np.random.default_rng(seed)
    a = np.zeros((len(y), 2), "f4")
    a[y == 1] = 1
    neg = np.flatnonzero((source == 1) & (y == 0))
    n = len(neg)
    if n <= 28:
        a[neg] = 1
    else:
        a[rng.choice(neg, 28, replace=False), 0] = 1
        order = neg[np.argsort(-score[neg], kind="stable")]
        # Hard stratum: eight of the teacher's top 20 non-relevant items.
        # Avoid oversampling the easy stratum in tiny markets.
        if n < 48:
            a[:, 1] = a[:, 0]
        else:
            a[rng.choice(order[:20], 8, replace=False), 1] = 20 / 8 * (28 / n)
            a[rng.choice(order[20:], 20, replace=False), 1] = (n - 20) / 20 * (28 / n)
    # Extras share a draw across arms, based on raw item ID (independent
    # of the other graph's order). Each extra is eligible with probability 1/12.
    return a


def matrix(x, aux, ex, basecols):
    return np.column_stack((x[:, basecols], aux, ex[:, 1:]))


def sample(root, day, threads):
    from blockio import BASE, WIDTH, batches
    from sequence import inputs

    assert 4 <= day <= 10
    model = load_model(root / "teacher.cbm")
    names = (root / "data/features.txt").read_text().split()
    assert names == model.feature_names_
    basecols = [names.index(n) for n in FIELDS]
    store = []
    with (root / f"data/{day}.bin").open("rb") as stream:
        for meta, hist, r in batches(stream, 13):
            x = r[:, 2 : 2 + BASE].view("f4")
            ex = r[:, WIDTH:].view("f4")
            score = raw_score(model, x, threads)
            src = ex[:, 0].astype("i4")
            aux = inputs(meta, hist, r[:, :WIDTH])[0][:, BASE:]
            f = matrix(x, aux, ex, basecols)
            start = 0
            for d, gid, row, uid, anchor, total, known, n in meta:
                assert d == day and uid == row
                s = slice(start, start + n)
                y = r[s, 1]
                assert y.sum() > 0
                seed = [d, gid, uid & 0xFFFFFFFF, 5491]
                w = draw(src[s], y, score[s], seed)
                mask = (src[s] != 1) & (y == 0)
                z = r[s, 0].astype("u4") ^ np.uint32((uid + gid * 17 + d * 461) & 0xFFFFFFFF)
                z ^= z >> 16
                z *= np.uint32(0x7FEB352D)
                z ^= z >> 15
                w[mask & (z % 12 == 0)] = 1.0
                keep = w.max(1) > 0
                store.append(
                    (
                        (gid, uid),
                        np.column_stack([y[keep], src[s][keep], w[keep], f[s][keep]]).astype("f4"),
                    )
                )
                start += n
    store.sort(key=lambda x: x[0])
    sizes = np.array([len(r) for _, r in store], dtype="i4")
    a = np.concatenate([r for _, r in store])
    print(
        "Day", day, "groups", len(store), "sampled", len(a), "positives", a[:, 0].sum(), flush=True
    )
    assert np.isfinite(a).all()
    np.savez(root / f"data/sample{day}.npz", sizes=sizes, a=a)


def train(root, code, threads, days=range(10, 3, -1)):
    import sys

    if sys.platform == "darwin":
        import torch  # noqa: F401 - load OpenMP before LightGBM on macOS
    import lightgbm as lgb

    t = monotonic()
    chunks = []
    sizes = []
    col = columns(code)
    for d in days:
        with np.load(root / f"data/sample{d}.npz") as data:
            a = data["a"]
            counts = data["sizes"]
        w = a[:, 2 + int("H" in code)]
        include = ((a[:, 1].astype("i4") & sources(code)) != 0) & (w > 0)
        offset = np.cumsum(counts) - counts
        hits = np.add.reduceat(include * a[:, 0], offset)
        m = np.add.reduceat(include.astype("i4"), offset)
        use = (hits > 0) & (m > hits)
        ids = np.flatnonzero(include & np.repeat(use, counts))
        chunks.append(a[np.ix_(ids, [0, 2 + int("H" in code)] + [i + 4 for i in col])])
        sizes.append(m[use])
    group = np.concatenate(sizes)
    a = np.concatenate(chunks)
    del chunks
    assert group.sum() == len(a)
    print(code, "queries", len(group), "rows", len(a), "positive", int(a[:, 0].sum()), flush=True)
    rank = "L" in code
    ds = lgb.Dataset(
        a[:, 2:],
        label=a[:, 0],
        weight=a[:, 1],
        group=group if rank else None,
        feature_name=[NAMES[i] for i in col],
    )
    params = dict(
        objective="lambdarank" if rank else "binary",
        metric="None",
        max_bin=63,
        learning_rate=0.08,
        num_leaves=23,
        min_data_in_leaf=140,
        lambda_l2=2.0,
        num_threads=threads,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
        feature_fraction=0.82,
        seed=518,
    )
    if rank:
        params.update(lambdarank_truncation_level=10, label_gain=[0, 1], lambdarank_norm=True)
    model = lgb.train(params, ds, num_boost_round=105)
    out = root / "models"
    out.mkdir(exist_ok=True)
    model.save_model(str(out / (code + ".txt")))
    print(code, "seconds", round(monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("step", choices=["teacher", "sample", "fit"])
    p.add_argument("--day", type=int)
    p.add_argument("--code", choices=VARIANTS)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    if a.step == "teacher":
        teacher(a.root, a.threads)
    elif a.step == "sample":
        sample(a.root, a.day, a.threads)
    else:
        for code in [a.code] if a.code else VARIANTS:
            train(a.root, code, a.threads)
