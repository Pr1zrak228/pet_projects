"""Train each temporal split independently and evaluate ALS against all four baselines."""

import argparse
from collections import defaultdict
from datetime import date
import json
import math
from pathlib import Path
from statistics import fmean, stdev
from tempfile import TemporaryDirectory

import duckdb
import numpy as np

from als import CONTACT_BONUS, EVENT_WEIGHT, PARAMS, train
from baseline import avito_timestamp
from personalized_baseline import (
    HERE, HISTORY, HISTORY_GROUPS, HORIZON, K, SPLITS, Popularity, UserScore,
    fit_history, get_targets, load_data, summarize,
)

# Only the 201+ group beat region + category on validation. Freeze before testing.
ALS_MIN_HISTORY = 201


def target_users(folder: Path, cutoff: date):
    """Limit scoring to users in the evaluation cohort, including those with no history."""
    with duckdb.connect() as db:
        return db.execute("""
            SELECT DISTINCT user_id FROM read_parquet(?)
            WHERE timestamp >= ? AND timestamp < ?
              AND eid IN (SELECT mapped_eid FROM read_csv(?, header=true))
            ORDER BY user_id
        """, [str(folder / "eval_user_events.pq"), avito_timestamp(cutoff),
              avito_timestamp(cutoff + HORIZON), str(folder / "contact_eids.csv")]).fetchnumpy()["user_id"]


def paired_comparison(als, reference):
    differences = [a.recall - b.recall for a, b in zip(als, reference, strict=True)]
    avg = fmean(differences)
    margin = 1.96 * stdev(differences) / math.sqrt(len(differences)) if len(differences) > 1 else 0
    return {
        "delta": avg,
        "ci95": [avg - margin, avg + margin],
        "better": sum(d > 0 for d in differences),
        "worse": sum(d < 0 for d in differences),
        "equal": sum(d == 0 for d in differences),
    }


def report_group(scores, seen_slots):
    return {
        "users": len(scores["als"]),
        "users_with_new_targets": sum(row.new_targets > 0 for row in scores["als"]),
        "als_mean_seen_slots": fmean(seen_slots),
        "models": {name: summarize(rows) for name, rows in scores.items()},
        "als_vs_region_category": paired_comparison(scores["als"], scores["region_category"]),
    }


def count_repeats(db, users, recommendations):
    """Count positions occupied by items in the same user's 14-day history."""
    db.register("als_top", {"user_id": np.repeat(users, K), "item_id": recommendations.ravel()})
    try:
        return dict(db.execute("""
            SELECT user_id, count(*) FROM als_top
            SEMI JOIN history USING (user_id, item_id) GROUP BY user_id
        """).fetchall())
    finally:
        db.unregister("als_top")


def compare(db, cutoff, users, recommendations):
    history = fit_history(db, cutoff)
    previous = Popularity(db)
    sizes = dict(db.execute("SELECT user_id, count(*) FROM history GROUP BY user_id").fetchall())
    targets, seen = defaultdict(set), defaultdict(set)
    for user, item, _, _, _, repeated in get_targets(db, cutoff):
        targets[user].add(item)
        if repeated:
            seen[user].add(item)
    if not np.array_equal(users, sorted(targets)):
        raise ValueError("ALS and popularity evaluation cohorts differ")
    if recommendations.shape != (len(users), K):
        raise ValueError("Unexpected shape for ALS recommendations")

    scores = defaultdict(list)
    segments = defaultdict(lambda: defaultdict(list))
    routed = []
    repeats = count_repeats(db, users, recommendations)
    segment_repeats = defaultdict(list)
    for user, als_items in zip(users.tolist(), recommendations, strict=True):
        results = previous.recommend(user)
        results["als"] = als_items.tolist()
        length = sizes.get(user, 0)
        label = next(label for upper, label in HISTORY_GROUPS if length <= upper)
        segment_repeats[label].append(repeats.get(user, 0))
        if length == 0 and results["als"] != results["global"]:
            raise ValueError("Cold-start ranking must match Global Popularity")
        new_targets = targets[user] - seen[user]
        for name, items in results.items():
            if len(items) != K or len(set(items)) != K:
                raise ValueError(f"Invalid recommendations for {user} in {name}")
            hits = targets[user].intersection(items)
            row = UserScore(len(hits) / len(targets[user]), len(hits),
                            len(hits & new_targets), len(new_targets))
            scores[name].append(row)
            segments[label][name].append(row)
        source = "als" if length >= ALS_MIN_HISTORY else "region_category"
        routed.append(scores[source][-1])
    return {
        "history_start": (cutoff - HISTORY).isoformat(),
        "cutoff": cutoff.isoformat(),
        "end_exclusive": (cutoff + HORIZON).isoformat(),
        "train_users": history["users"],
        "train_items": history["listings"],
        "train_pairs": history["user_item_pairs"],
        "target_pairs": sum(map(len, targets.values())),
        **report_group(scores, [repeats.get(user, 0) for user in targets]),
        "history_rule": {
            "als_min_history": ALS_MIN_HISTORY,
            **summarize(routed),
            "vs_region_category": paired_comparison(routed, scores["region_category"]),
        },
        "segments": {label: report_group(segments[label], segment_repeats[label])
                     for _, label in HISTORY_GROUPS if label in segments},
    }


def evaluate_rankings(folder, rankings):
    report = {
        "k": K, "parameters": PARAMS,
        "event_weight": EVENT_WEIGHT, "contact_bonus": CONTACT_BONUS,
        "allow_seen": True, "cold_start": "global",
        "search": "exact inner product over all items in the 14-day history",
    }
    with TemporaryDirectory() as tmp, duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET temp_directory = ?", [tmp])
        db.execute("SET preserve_insertion_order=false")
        load_data(db, folder)
        for name, cutoff in SPLITS.items():
            result = compare(db, cutoff, *rankings[name])
            report[name] = result
            print(name, {k: v["recall@200"] for k, v in result["models"].items()}, flush=True)
    return report


def run(folder, model_path, predictions_dir=None):
    rankings = {}
    for name, cutoff in SPLITS.items():
        model = train(folder, cutoff)
        users = target_users(folder, cutoff)
        rankings[name] = (users, model.recommend(users, progress=True))
        if predictions_dir is not None:
            path = predictions_dir / f"predictions_{name}.npz"
            temporary = path.with_suffix(".tmp.npz")
            np.savez(temporary, users=users, ranking=rankings[name][1])
            temporary.replace(path)
        if name == "test" and model_path:
            model.save(model_path)
        del model
    return evaluate_rankings(folder, rankings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--output", type=Path, default=HERE / "als_results.json")
    parser.add_argument("--save-model", type=Path, help="Optional .npz for the model at the test cutoff")
    parser.add_argument("--predictions-dir", type=Path, help="Save ranked IDs for hybrid retrieval")
    args = parser.parse_args()
    if args.predictions_dir is not None:
        args.predictions_dir.mkdir(parents=True, exist_ok=True)
    result = run(args.data, args.save_model, args.predictions_dir)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
