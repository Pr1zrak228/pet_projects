"""Compare two Item2Vec modes with the already scored Avito baselines."""

import argparse
from collections import defaultdict
from itertools import chain
import json
from pathlib import Path
from statistics import fmean

import duckdb
import numpy as np

from baseline import avito_timestamp
from item2vec import (
    HALF_LIFE, MIN_USERS_PER_ITEM, PARAMETERS, RECENT_ITEMS, SESSION_GAP_MINUTES,
    Item2VecModel, history_bounds, train,
)
from personalized_baseline import HERE, HISTORY, HISTORY_GROUPS, HORIZON, K, SPLITS, UserScore, summarize


def evaluation_data(folder, cutoff):
    path = str(folder / "eval_user_events.pq")
    start, end = history_bounds(cutoff)
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        db.execute("""
            CREATE TEMP TABLE targets AS
            SELECT DISTINCT user_id, item_id FROM read_parquet(?)
            WHERE timestamp >= ? AND timestamp < ?
              AND eid IN (SELECT mapped_eid FROM read_csv(?, header=true))
        """, [path, end, avito_timestamp(cutoff + HORIZON), str(folder / "contact_eids.csv")])
        target_rows = db.execute("""
            SELECT user_id, list(item_id ORDER BY item_id) FROM targets GROUP BY user_id
            ORDER BY user_id
        """).fetchall()
        history = dict(db.execute("""
            WITH pairs AS (
                SELECT user_id, item_id, max(timestamp) AS last_event FROM read_parquet(?)
                SEMI JOIN (SELECT DISTINCT user_id FROM targets) USING (user_id)
                WHERE timestamp >= ? AND timestamp < ? GROUP BY user_id, item_id
            )
            SELECT user_id, list(item_id ORDER BY last_event DESC, item_id)
            FROM pairs GROUP BY user_id
        """, [path, start, end]).fetchall())
    if not target_rows:
        raise ValueError("No contact targets in the evaluation window")
    return (
        np.array([user for user, _ in target_rows], dtype=np.uint32),
        [set(items) for _, items in target_rows],
        [np.asarray(history.get(user, ()), dtype=np.uint32) for user, _ in target_rows],
    )


def report_group(stats):
    return {
        "users": len(stats["item2vec"]),
        "users_with_new_targets": sum(s.new_targets > 0 for s in stats["item2vec"]),
        "models": {name: summarize(values) for name, values in stats.items()},
    }


def score(cutoff, model, targets, histories, regular, novel, warm):
    stats = defaultdict(list)
    segments = defaultdict(lambda: defaultdict(list))
    repeats = []
    novel_targets = []
    for goals, history, with_seen, without_seen in zip(targets, histories, regular, novel, strict=True):
        seen = set(history.tolist())
        new_goals = goals - seen
        novel_targets.extend(new_goals)
        segment = next(label for upper, label in HISTORY_GROUPS if len(seen) <= upper)
        for name, ordered in [("item2vec", with_seen), ("item2vec_novel_only", without_seen)]:
            items = set(ordered.tolist())
            if len(items) != K or (name == "item2vec_novel_only" and items & seen):
                raise ValueError("Invalid top-200 or a repeat in the novel-only recommendations")
            hits = goals & items
            entry = UserScore(len(hits) / len(goals), len(hits), len(hits & new_goals), len(new_goals))
            stats[name].append(entry)
            segments[segment][name].append(entry)
            if name == "item2vec":
                repeats.append(len(items & seen))

    candidate_items = np.array(list(chain.from_iterable(targets)), dtype=np.uint32)
    embedded = np.isin(candidate_items, model.item_ids)
    novel_embedded = np.isin(np.asarray(novel_targets, dtype=np.uint32), model.item_ids)
    profile_summary = {}
    for name, rows in stats.items():
        with_profile = sum(rows[int(i)].new_hits for i in warm)
        profile_summary[name] = {
            "new_hits_with_profile": with_profile,
            "new_hits_without_profile": sum(row.new_hits for row in rows) - with_profile,
        }
    return {
        "history_start": (cutoff - HISTORY).isoformat(),
        "cutoff": cutoff.isoformat(),
        "end_exclusive": (cutoff + HORIZON).isoformat(),
        "target_pairs": len(candidate_items),
        "item_embeddings": len(model.item_ids),
        "target_pairs_with_item_embedding": int(embedded.sum()),
        "new_target_pairs": len(novel_targets),
        "new_target_pairs_with_item_embedding": int(novel_embedded.sum()),
        "users_with_item2vec_profile": len(warm),
        "item2vec_mean_seen_slots": fmean(repeats),
        "novel_hits_by_profile": profile_summary,
        **report_group(stats),
        "segments": {label: report_group(segments[label])
                     for _, label in HISTORY_GROUPS if label in segments},
    }


def attach_baselines(results, previous):
    for field in ("history_start", "cutoff", "end_exclusive", "users", "target_pairs", "users_with_new_targets"):
        if results[field] != previous[field]:
            raise ValueError(f"Comparison cohort differs from the ALS run at {field}")
    results["models"].update(previous["models"])
    results["models"]["als_history_rule"] = previous["history_rule"]
    for label, group in results["segments"].items():
        old = previous["segments"][label]
        if (group["users"], group["users_with_new_targets"]) != (old["users"], old["users_with_new_targets"]):
            raise ValueError(f"Comparison cohort differs from the ALS run in segment {label}")
        group["models"].update(old["models"])
        routed = "als" if label == "201+" else "region_category"
        group["models"]["als_history_rule"] = old["models"][routed]


def run(folder, previous, checkpoint_dir=None, save_model=None):
    report = {
        "k": K, "parameters": PARAMETERS,
        "session_gap_minutes": SESSION_GAP_MINUTES,
        "min_users_per_item": MIN_USERS_PER_ITEM,
        "recent_items": RECENT_ITEMS, "profile_half_life_in_items": HALF_LIFE,
        "cold_start": "global popularity; seen items are excluded in novel-only mode",
    }
    for name, cutoff in SPLITS.items():
        path = checkpoint_dir / f"item2vec_{name}.npz" if checkpoint_dir else None
        model = Item2VecModel.load(path) if path and path.exists() else train(folder, cutoff)
        users, targets, histories = evaluation_data(folder, cutoff)
        regular, novel, warm = model.recommend_both(histories)
        part = score(cutoff, model, targets, histories, regular, novel, warm)
        if previous is not None:
            attach_baselines(part, previous[name])
        report[name] = part
        if checkpoint_dir:
            np.savez(checkpoint_dir / f"item2vec_predictions_{name}.npz",
                     users=users, regular=regular, novel=novel)
        if name == "test" and save_model:
            model.save(save_model)
        print(name, {key: part["models"][key] for key in ("item2vec", "item2vec_novel_only")}, flush=True)
        del model
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--previous", type=Path, default=HERE / "als_results.json")
    parser.add_argument("--output", type=Path, default=HERE / "item2vec_results.json")
    parser.add_argument("--save-model", type=Path, help="Optional test-cutoff .npz")
    parser.add_argument("--checkpoints", type=Path, help="Optional directory of matching models and rankings")
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text(encoding="utf-8"))
    report = run(args.data, previous, args.checkpoints, args.save_model)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
