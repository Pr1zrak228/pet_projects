"""Reproduce the Avito EDA and the four popularity baselines with DuckDB."""

import argparse
from collections import defaultdict
from datetime import date, timedelta
from heapq import merge
from itertools import chain
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import tempfile
from typing import NamedTuple

import duckdb

from baseline import avito_timestamp


HERE = Path(__file__).resolve().parents[1]
SPLITS = {"validation": date(2026, 4, 1), "test": date(2026, 4, 8)}
K = 200
INTERESTS = 3
HISTORY = timedelta(days=14)
HORIZON = timedelta(days=7)
HISTORY_GROUPS = [(0, "0"), (10, "1–10"), (50, "11–50"), (200, "51–200"), (math.inf, "201+")]


def record(db, query):
    cursor = db.execute(query)
    return dict(zip((c[0] for c in cursor.description), cursor.fetchall()[0]))


def load_data(db, folder, *, first_cutoff=None):
    db.read_parquet(str(folder / "eval_user_events.pq")).create_view("events")
    db.read_parquet(str(folder / "item_features.parquet")).create_view("features")
    db.execute("CREATE TEMP TABLE contacts AS SELECT mapped_eid FROM read_csv(?, header=true)",
               [str(folder / "contact_eids.csv")])
    # Only project static attributes. All counts, pools and profiles are fit per cutoff.
    db.execute("""
        CREATE TEMP TABLE catalog AS
        SELECT item_id, region_id_y AS region, category_ext_y AS category
        FROM features SEMI JOIN (
            SELECT DISTINCT item_id FROM events WHERE timestamp >= ? AND timestamp < ?
        ) USING (item_id)
    """, [avito_timestamp((first_cutoff or min(SPLITS.values())) - HISTORY),
          avito_timestamp(max(SPLITS.values()) + HORIZON)])
    count, unique = db.execute("SELECT count(*), count(DISTINCT item_id) FROM catalog").fetchall()[0]
    if count != unique:
        raise ValueError("The item catalog must have one row per item_id")


def explore(db):
    summary = record(db, """
        SELECT count(*) AS events, count(DISTINCT user_id) AS users,
               count(DISTINCT item_id) AS items, count(DISTINCT eid) AS event_types,
               count(*) FILTER (WHERE eid IN (SELECT mapped_eid FROM contacts)) AS contact_events,
               count(*) FILTER (WHERE user_id IS NULL OR item_id IS NULL OR eid IS NULL
                                OR timestamp IS NULL) AS incomplete_rows,
               epoch_ms(min(timestamp))::VARCHAR AS first_event,
               epoch_ms(max(timestamp))::VARCHAR AS last_event
        FROM events
    """)
    summary["daily"] = [
        {"day": day, "active_users": users, "contact_users": buyers}
        for day, users, buyers in db.execute("""
            SELECT epoch_ms(timestamp)::DATE::VARCHAR AS day, count(DISTINCT user_id),
                   count(DISTINCT user_id) FILTER (WHERE eid IN (SELECT mapped_eid FROM contacts))
            FROM events GROUP BY 1 ORDER BY 1
        """).fetchall()
    ]
    return summary


def fit_history(db, cutoff):
    """Reduce all interactions before the cutoff to one vote per user and item."""
    db.execute("""
        CREATE OR REPLACE TEMP TABLE history AS
        SELECT user_id, item_id, max(timestamp) AS last_ts, count(*) AS events
        FROM events WHERE timestamp >= ? AND timestamp < ?
        GROUP BY user_id, item_id
    """, [avito_timestamp(cutoff - HISTORY), avito_timestamp(cutoff)])
    db.execute("""
        CREATE OR REPLACE TEMP TABLE popularity AS
        SELECT p.*, region, category FROM (
            SELECT item_id, count(*) AS visitors FROM history GROUP BY item_id
        ) p LEFT JOIN catalog USING (item_id)
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE interests AS
        SELECT user_id, region, category, count(*) AS n_items, max(last_ts) AS last_ts
        FROM history JOIN popularity USING (item_id)
        WHERE region IS NOT NULL AND category IS NOT NULL
        GROUP BY user_id, region, category
    """)
    db.execute("""
        CREATE OR REPLACE TEMP TABLE home AS
        SELECT user_id, region, sum(n_items) AS region_items
        FROM interests GROUP BY user_id, region
        QUALIFY row_number() OVER (
            PARTITION BY user_id ORDER BY sum(n_items) DESC, max(last_ts) DESC, region
        ) = 1
    """)
    summary = record(db, """
        SELECT count(*) AS listings, count(*) FILTER (WHERE visitors = 1) AS single_visitor,
               count(*) FILTER (WHERE region IS NULL OR category IS NULL) AS missing_features,
               count(DISTINCT region) AS regions, count(DISTINCT category) AS categories,
               sum(visitors) AS user_item_pairs
        FROM popularity
    """)
    summary.update(record(db, """
        WITH per_user AS (
            SELECT user_id, count(*) AS items, sum(events) AS actions FROM history GROUP BY user_id
        )
        SELECT count(*) AS users, sum(actions) AS events, median(items) AS median_items,
               quantile_cont(items, 0.9) AS p90_items, median(actions) AS median_events
        FROM per_user
    """))
    summary.update(record(db, """
        WITH stats AS (
            SELECT user_id, sum(n_items) AS total, count(DISTINCT category) AS categories,
                   count(DISTINCT region) AS regions
            FROM interests GROUP BY user_id
        )
        SELECT median(categories) AS median_categories, median(regions) AS median_regions,
               avg(region_items / total) AS mean_top_region_share,
               count(*) FILTER (WHERE categories = 1) AS single_category_users
        FROM stats JOIN home USING (user_id)
    """))
    return summary


def pools(db, dimensions):
    """One top-200 per segment. Each item belongs to just one segment per model."""
    rows = db.execute(f"""
        WITH ranked AS (
            SELECT {dimensions}, item_id, row_number() OVER (
                PARTITION BY {dimensions} ORDER BY visitors DESC, item_id
            ) AS pos
            FROM popularity WHERE region IS NOT NULL AND category IS NOT NULL
        )
        SELECT {dimensions}, list(item_id ORDER BY pos)
        FROM ranked WHERE pos <= ? GROUP BY {dimensions}
    """, [K]).fetchall()
    return {tuple(row[:-1]): row[-1] for row in rows}


def category_profiles(db, local):
    scope = "JOIN home USING (user_id, region)" if local else ""
    rows = db.execute(f"""
        SELECT user_id, category, sum(n_items) AS weight
        FROM interests {scope} GROUP BY user_id, category
        QUALIFY row_number() OVER (
            PARTITION BY user_id ORDER BY sum(n_items) DESC, max(last_ts) DESC, category
        ) <= ?
        ORDER BY user_id, weight DESC, category
    """, [INTERESTS]).fetchall()
    profiles = defaultdict(list)
    for user, category, weight in rows:
        profiles[user].append((category, weight))
    return profiles


def weighted_items(items, weight):
    for rank, item in enumerate(items, 1):
        yield rank / weight, item


def mix_categories(profile, buckets, prefix=()):
    # Lower rank / interest comes first. An item_id breaks ties deterministically.
    streams = [weighted_items(buckets[prefix + (category,)], weight)
               for category, weight in profile]
    return (item for _, item in merge(*streams))


def take_unique(*sources):
    selected = {}
    for item in chain.from_iterable(sources):
        selected[item] = None
        if len(selected) == K:
            return list(selected)
    raise ValueError("Fewer than 200 distinct candidates in history")


class Popularity:
    """A shared popularity ordering with region and category restrictions."""

    def __init__(self, db):
        self.global_top = [row[0] for row in db.execute("""
            SELECT item_id FROM popularity ORDER BY visitors DESC, item_id LIMIT ?
        """, [K]).fetchall()]
        self.region = dict(db.execute("SELECT user_id, region FROM home").fetchall())
        self.profile = category_profiles(db, local=False)
        self.local_profile = category_profiles(db, local=True)
        self.by_region = pools(db, "region")
        self.by_category = pools(db, "category")
        self.by_both = pools(db, "region, category")

    def recommend(self, user):
        region = self.region.get(user)
        local = self.by_region.get((region,), ())
        categories = mix_categories(self.profile.get(user, ()), self.by_category)
        joint = mix_categories(self.local_profile.get(user, ()), self.by_both, (region,))
        return {
            "global": self.global_top,
            "region": take_unique(local, self.global_top),
            "category": take_unique(categories, self.global_top),
            "region_category": take_unique(joint, local, self.global_top),
        }


def get_targets(db, cutoff):
    db.execute("""
        CREATE OR REPLACE TEMP TABLE targets AS
        SELECT DISTINCT user_id, item_id FROM events
        WHERE timestamp >= ? AND timestamp < ?
          AND eid IN (SELECT mapped_eid FROM contacts)
    """, [avito_timestamp(cutoff), avito_timestamp(cutoff + HORIZON)])
    rows = db.execute("""
        SELECT t.user_id, t.item_id, c.region, c.category, p.item_id IS NOT NULL AS known,
               h.item_id IS NOT NULL AS seen
        FROM targets t LEFT JOIN catalog c USING (item_id)
        LEFT JOIN popularity p USING (item_id)
        LEFT JOIN history h USING (user_id, item_id)
        ORDER BY t.user_id, t.item_id
    """).fetchall()
    if not rows:
        raise ValueError("No contact targets in this window")
    return rows


class UserScore(NamedTuple):
    recall: float
    hits: int
    new_hits: int
    new_targets: int


def summarize(rows):
    novel = [r.new_hits / r.new_targets for r in rows if r.new_targets]
    return {
        "recall@200": fmean(r.recall for r in rows),
        "hits": sum(r.hits for r in rows),
        "hits_new_to_user": sum(r.new_hits for r in rows),
        "recall_new_to_user@200": fmean(novel) if novel else None,
        "users_with_hits": sum(r.hits > 0 for r in rows),
    }


def evaluate(db, model, cutoff):
    sizes = dict(db.execute("SELECT user_id, count(*) FROM history GROUP BY user_id").fetchall())
    truth, seen = defaultdict(set), defaultdict(set)
    reachable = defaultdict(int)
    region_matches = category_matches = joint_matches = missing = 0
    for user, item, region, category, known, repeated in get_targets(db, cutoff):
        truth[user].add(item)
        reachable[user] += known
        if repeated:
            seen[user].add(item)
        missing += region is None or category is None
        same_region = user in model.region and model.region[user] == region
        region_matches += same_region
        category_matches += any(c == category for c, _ in model.profile.get(user, ()))
        joint_matches += same_region and any(c == category for c, _ in model.local_profile.get(user, ()))

    measures = defaultdict(list)
    segments = defaultdict(list)
    for user, targets in truth.items():
        predictions = model.recommend(user)
        new_targets = targets - seen[user]
        for name, items in predictions.items():
            if len(items) != K or len(set(items)) != K:
                raise ValueError(f"Invalid list for {name}, user {user}")
            hits = targets.intersection(items)
            measures[name].append(UserScore(
                len(hits) / len(targets), len(hits), len(hits & new_targets), len(new_targets)
            ))
        n = sizes.get(user, 0)
        segment = next(label for upper, label in HISTORY_GROUPS if n <= upper)
        segments[segment].append((measures["global"][-1].recall, measures["region_category"][-1].recall))

    delta = [p.recall - g.recall for p, g in zip(measures["region_category"], measures["global"])]
    margin = 1.96 * stdev(delta) / math.sqrt(len(delta)) if len(delta) > 1 else 0
    return {
        "target_users": len(truth), "target_pairs": sum(map(len, truth.values())),
        "users_without_history": len(truth.keys() - sizes.keys()),
        "users_with_new_targets": sum(r.new_targets > 0 for r in measures["global"]),
        "missing_target_features": missing, "known_target_pairs": sum(reachable.values()),
        "seen_by_user_pairs": sum(map(len, seen.values())),
        "oracle_recall@200": fmean(min(K, reachable[u]) / len(t) for u, t in truth.items()),
        "matches_primary_region": region_matches, "matches_top_categories": category_matches,
        "matches_local_interests": joint_matches,
        "models": {name: summarize(rows) for name, rows in measures.items()},
        "paired_delta": fmean(delta), "paired_delta_95ci": [fmean(delta) - margin, fmean(delta) + margin],
        "segments": {
            label: {"users": len(rows), "global": fmean(x for x, _ in rows),
                    "region_category": fmean(y for _, y in rows)}
            for label, rows in segments.items()
        },
    }


def run(folder):
    with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET temp_directory = ?", [tmp])
        db.execute("SET preserve_insertion_order=false")
        load_data(db, folder)
        results = {"eda": explore(db), "k": K, "max_categories": INTERESTS}
        for name, cutoff in SPLITS.items():
            history = fit_history(db, cutoff)
            model = Popularity(db)
            results[name] = {
                "history_start": (cutoff - HISTORY).isoformat(), "cutoff": cutoff.isoformat(),
                "end_exclusive": (cutoff + HORIZON).isoformat(), "history": history,
                **evaluate(db, model, cutoff),
            }
            del model
            print(name, results[name]["models"], flush=True)
        return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "personalized_results.json")
    args = parser.parse_args()
    report = run(args.data)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
