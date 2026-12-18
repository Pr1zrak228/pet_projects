"""Build point-in-time features for the two Avito hybrid candidate lists."""

import argparse
from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from baseline import avito_timestamp
from compare_item2vec import evaluation_data
from hybrid_retrieval import Quotas, Sources, read_ranking, regional_rankings, store_npz, take_candidates
from personalized_baseline import HERE, HISTORY, HISTORY_GROUPS, K, SPLITS


CUTOFFS = {"train": date(2026, 3, 25), **SPLITS}
POOLS = ("hybrid", "hybrid_for_novelty")
DAY_MS = 86_400_000
FEATURES = (
    "retrieval_rank", "als_rank", "region_rank",
    "seen", "pair_events", "pair_contacts", "pair_last_days", "pair_last_contact_days",
    "item_users", "item_events", "item_contact_users", "item_events_3d",
    "item_first_days", "item_last_days", "item_contact_user_rate",
    "user_items", "user_contacts", "category_affinity", "region_affinity",
    "top_category_share_item", "top_region_share_item",
)


def candidate_arrays(data, work, split, users, histories, quota_report):
    if split == "train":
        cutoff = CUTOFFS[split]
        als_path = work / f"ranker_als_{cutoff}.npz"
        if not als_path.is_file():
            from als import train
            model = train(data, cutoff)
            store_npz(als_path, users=users, ranking=model.recommend(users, progress=True))
            del model
        als, = read_ranking(als_path, users, "ranking")
        region = regional_rankings(data, work, f"ranker_train_{cutoff}", cutoff, users)
        quotas = {pool: {label: Quotas(**settings) for label, settings in quota_report[pool].items()}
                  for pool in POOLS}
        uses_item2vec = any(q.item2vec or q.item2vec_novel for group in quotas.values() for q in group.values())
        if uses_item2vec:
            from item2vec import train
            regular, novel, _ = train(data, cutoff).recommend_both(histories)
        else:
            regular = novel = np.empty((len(users), 0), dtype=np.uint32)
        selected = {pool: [] for pool in POOLS}
        for history, als_list, region_list, regular_list, novel_list in zip(
            histories, als, region, regular, novel, strict=True
        ):
            label = next(label for limit, label in HISTORY_GROUPS if len(history) <= limit)
            sources = Sources(history[:K].tolist(), als_list.tolist(), regular_list.tolist(),
                              novel_list.tolist(), region_list.tolist())
            for pool in POOLS:
                selected[pool].append(take_candidates(sources, quotas[pool][label]))
        candidates = {pool: np.asarray(rows, dtype=np.uint32) for pool, rows in selected.items()}
    else:
        als, = read_ranking(work / f"predictions_{split}.npz", users, "ranking")
        region, = read_ranking(work / f"region_category_predictions_{split}.npz", users, "ranking")
        candidates = dict(zip(POOLS, read_ranking(work / f"hybrid_predictions_{split}.npz", users, *POOLS),
                              strict=True))
    return candidates, als, region


def prepare_statistics(db, data, cutoff):
    end = avito_timestamp(cutoff)
    start = avito_timestamp(cutoff - HISTORY)
    db.execute("CREATE TEMP TABLE contacts AS SELECT mapped_eid FROM read_csv(?, header=true)",
               [str(data / "contact_eids.csv")])
    db.execute("""
        CREATE TEMP TABLE pairs AS
        WITH events AS (
            SELECT user_id, item_id, timestamp, eid IN (SELECT mapped_eid FROM contacts) AS contact
            FROM read_parquet(?) WHERE timestamp >= ? AND timestamp < ?
        )
        SELECT user_id, item_id, count(*)::INT AS n, count(*) FILTER (WHERE contact)::INT AS contacts,
            count(*) FILTER (WHERE timestamp >= ?)::INT AS n3d,
            min(timestamp) AS first_ts, max(timestamp) AS last_ts,
            max(timestamp) FILTER (WHERE contact) AS last_contact
        FROM events GROUP BY 1,2
    """, [str(data / "eval_user_events.pq"), start, end, end - 3 * DAY_MS])
    db.execute("""
        CREATE TEMP TABLE item_stats AS
        WITH counts AS (
            SELECT item_id, count(*) AS users, sum(n) AS events,
                count(*) FILTER (WHERE contacts > 0) AS contact_users, sum(n3d) AS events_3d,
                min(first_ts) AS first_ts, max(last_ts) AS last_ts
            FROM pairs GROUP BY item_id
        )
        SELECT c.*, f.region_id_y AS region, f.category_ext_y AS category FROM counts c
        LEFT JOIN read_parquet(?) f USING(item_id)
    """, [str(data / "item_features.parquet")])
    db.execute("""
        CREATE TEMP TABLE user_stats AS
        SELECT user_id, count(*) AS n, sum(contacts) AS contacts FROM pairs GROUP BY user_id
    """)
    db.execute("""
        CREATE TEMP TABLE affinity AS
        SELECT p.user_id, category, region, grouping(region) AS by_category, count(*) AS n
        FROM pairs p JOIN item_stats i USING(item_id)
        WHERE region IS NOT NULL AND category IS NOT NULL
        GROUP BY GROUPING SETS ((p.user_id, category), (p.user_id, region))
    """)
    db.execute("""
        CREATE TEMP TABLE affinity_max AS
        SELECT user_id, max(n) FILTER (WHERE by_category=1) AS top_category,
            max(n) FILTER (WHERE by_category=0) AS top_region
        FROM affinity GROUP BY user_id
    """)


FEATURE_QUERY = """
WITH edge AS (SELECT ?::BIGINT AS t)
SELECT
    c.pos::FLOAT AS retrieval_rank,
    coalesce(a.pos, 201)::FLOAT AS als_rank,
    coalesce(r.pos, 201)::FLOAT AS region_rank,
    (p.n IS NOT NULL)::FLOAT AS seen,
    coalesce(p.n, 0)::FLOAT AS pair_events,
    coalesce(p.contacts, 0)::FLOAT AS pair_contacts,
    coalesce((t-p.last_ts)/86400000, 15)::FLOAT AS pair_last_days,
    coalesce((t-p.last_contact)/86400000, 15)::FLOAT AS pair_last_contact_days,
    i.users::FLOAT AS item_users,
    i.events::FLOAT AS item_events,
    i.contact_users::FLOAT AS item_contact_users,
    i.events_3d::FLOAT AS item_events_3d,
    ((t-i.first_ts)/86400000)::FLOAT AS item_first_days,
    ((t-i.last_ts)/86400000)::FLOAT AS item_last_days,
    (i.contact_users/i.users)::FLOAT AS item_contact_user_rate,
    coalesce(u.n, 0)::FLOAT AS user_items,
    coalesce(u.contacts, 0)::FLOAT AS user_contacts,
    coalesce(cat.n/u.n, 0)::FLOAT AS category_affinity,
    coalesce(geo.n/u.n, 0)::FLOAT AS region_affinity,
    coalesce(cat.n/m.top_category, 0)::FLOAT AS top_category_share_item,
    coalesce(geo.n/m.top_region, 0)::FLOAT AS top_region_share_item
FROM candidates c CROSS JOIN edge
JOIN item_stats i ON c.item_id=i.item_id
LEFT JOIN pairs p ON c.user_id=p.user_id AND c.item_id=p.item_id
LEFT JOIN user_stats u ON c.user_id=u.user_id
LEFT JOIN als_list a ON c.user_id=a.user_id AND c.item_id=a.item_id
LEFT JOIN region_list r ON c.user_id=r.user_id AND c.item_id=r.item_id
LEFT JOIN affinity cat ON c.user_id=cat.user_id AND i.category=cat.category AND cat.by_category=1
LEFT JOIN affinity geo ON c.user_id=geo.user_id AND i.region=geo.region AND geo.by_category=0
LEFT JOIN affinity_max m ON c.user_id=m.user_id
ORDER BY c.user_id,c.pos
"""


def save_features(db, prefix, users, item_ids, base, end):
    db.register("candidates", {**base, "item_id": item_ids.ravel()})
    columns = db.execute(FEATURE_QUERY, [end]).fetchnumpy()
    db.unregister("candidates")
    if tuple(columns) != FEATURES or len(columns["seen"]) != item_ids.size:
        raise ValueError("Candidate-feature join changed the row or feature count")
    temporary = prefix.with_suffix(".tmp.npy")
    matrix = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32,
                                       shape=(item_ids.size, len(FEATURES)))
    for index, name in enumerate(FEATURES):
        matrix[:, index] = columns[name]
    matrix.flush()
    del matrix
    temporary.replace(prefix.with_suffix(".npy"))
    return columns["seen"].reshape(len(users), K).astype(bool)


def labels_and_history(candidates, targets, history):
    labels = np.zeros(candidates.shape, dtype=bool)
    lengths = np.empty(len(history), dtype=np.int32)
    new_counts = np.empty(len(history), dtype=np.int32)
    goal_counts = np.fromiter(map(len, targets), dtype=np.int32)
    for row, (items, goals, past) in enumerate(zip(candidates, targets, history, strict=True)):
        labels[row] = [item in goals for item in items.tolist()]
        lengths[row] = len(past)
        new_counts[row] = len(goals.difference(past.tolist()))
    return labels, lengths, goal_counts, new_counts


def prepare_split(data, workspace, split, quota_report):
    cutoff = CUTOFFS[split]
    users, targets, history = evaluation_data(data, cutoff)
    rankings, als, region = candidate_arrays(data, workspace, split, users, history, quota_report)
    base = {"user_id": np.repeat(users, K),
            "pos": np.tile(np.arange(1, K + 1, dtype=np.uint16), len(users))}
    with TemporaryDirectory(dir=workspace) as tmp, duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='1800MB'")
        db.execute("SET temp_directory = ?", [tmp])
        db.execute("SET preserve_insertion_order=false")
        prepare_statistics(db, data, cutoff)
        db.register("als_list", {**base, "item_id": als.ravel()})
        db.register("region_list", {**base, "item_id": region.ravel()})
        print(split, f"{len(users):,} users; point-in-time statistics ready", flush=True)
        for name, listing in rankings.items():
            prefix = workspace / f"ranker_features_{split}_{name}"
            seen = save_features(db, prefix, users, listing, base, avito_timestamp(cutoff))
            y, lengths, goal_counts, new_counts = labels_and_history(listing, targets, history)
            store_npz(prefix.with_suffix(".npz"), item_ids=listing, users=users, labels=y, seen=seen,
                      lengths=lengths, goal_counts=goal_counts, new_counts=new_counts)
            print(split, name, f"{listing.size:,} rows; {int(y.sum()):,} in-pool contacts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--workspace", type=Path, default=HERE.parent / "work")
    parser.add_argument("--quota-report", type=Path, default=HERE / "results/hybrid_retrieval_results.json")
    parser.add_argument("--splits", nargs="+", choices=tuple(CUTOFFS), default=list(CUTOFFS))
    args = parser.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=True)
    quota_report = json.loads(args.quota_report.read_text(encoding="utf-8"))["policies"]
    for split in args.splits:
        prepare_split(args.data, args.workspace, split, quota_report)
