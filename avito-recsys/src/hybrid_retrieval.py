"""Tune candidate quotas on validation and score the frozen policies on test."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import duckdb
import numpy as np

from compare_als import paired_comparison
from compare_item2vec import evaluation_data
from personalized_baseline import HERE, HISTORY_GROUPS, K, SPLITS, Popularity, UserScore, fit_history, load_data, summarize


@dataclass(frozen=True)
class Quotas:
    recent: int = 0
    als: int = 0
    item2vec: int = 0
    item2vec_novel: int = 0


REGION = Quotas()
ALS = Quotas(als=K)
RECENT = Quotas(recent=K)
GRID = (
    REGION, ALS, RECENT, Quotas(item2vec=K),
    *(Quotas(als=n) for n in (25, 50, 100, 150)),
    *(Quotas(recent=n) for n in (10, 25, 50, 100)),
    Quotas(item2vec=25), Quotas(item2vec=50), Quotas(item2vec_novel=25),
    *(Quotas(recent=r, als=a) for r, a in ((25, 25), (25, 50), (25, 100), (50, 50),
                                          (50, 100), (100, 100), (25, 150))),
    Quotas(als=50, item2vec=25), Quotas(als=100, item2vec=25),
    Quotas(recent=25, als=50, item2vec=25), Quotas(recent=25, als=50, item2vec_novel=25),
)
SEGMENTS = tuple(label for _, label in HISTORY_GROUPS)


class Sources(NamedTuple):
    recent: list
    als: list
    item2vec: list
    item2vec_novel: list
    region: list


def take_candidates(sources: Sources, quotas: Quotas):
    """Apply quotas to distinct items, letting regional recommendations fill the remainder."""
    selected = {}
    for items, limit in zip(sources, (quotas.recent, quotas.als, quotas.item2vec, quotas.item2vec_novel, K)):
        left = min(limit, K - len(selected))
        if left == 0:
            continue
        for item in items:
            if item not in selected:
                selected[item] = None
                left -= 1
                if left == 0:
                    break
    if len(selected) != K:
        raise ValueError("Candidate retrieval failed to fill top-200")
    return list(selected)


def user_score(items, goals, new_goals):
    hits = goals.intersection(items)
    return UserScore(len(hits) / len(goals), len(hits), len(hits & new_goals), len(new_goals))


def regional_rankings(data, predictions, name, cutoff, users):
    path = predictions / f"region_category_predictions_{name}.npz"
    if path.is_file():
        return read_ranking(path, users, "ranking")[0]
    with TemporaryDirectory() as tmp, duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        db.execute("SET temp_directory = ?", [tmp])
        db.execute("SET preserve_insertion_order=false")
        load_data(db, data, first_cutoff=min(cutoff, min(SPLITS.values())))
        fit_history(db, cutoff)
        model = Popularity(db)
        ranking = np.array([model.recommend(int(u))["region_category"] for u in users], dtype=np.uint32)
    store_npz(path, users=users, ranking=ranking)
    return ranking


def read_ranking(path, users, *keys):
    with np.load(path, allow_pickle=False) as stored:
        if not np.array_equal(stored["users"], users):
            raise ValueError(f"Evaluation user IDs differ in {path}")
        arrays = [stored[key] for key in keys]
    if any(arr.shape != (len(users), K) for arr in arrays):
        raise ValueError(f"Expected 200 ranked candidates per user in {path}")
    return arrays


def store_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def rows_for_split(data, predictions, name, cutoff):
    users, targets, histories = evaluation_data(data, cutoff)
    als, = read_ranking(predictions / f"predictions_{name}.npz", users, "ranking")
    regular, novel = read_ranking(predictions / f"item2vec_predictions_{name}.npz", users, "regular", "novel")
    regional = regional_rankings(data, predictions, name, cutoff, users)
    for user, goals, history, a, i, n, r in zip(users, targets, histories, als, regular, novel, regional, strict=True):
        recent = history.tolist()
        new_goals = goals.difference(recent)
        label = next(label for limit, label in HISTORY_GROUPS if len(recent) <= limit)
        yield (int(user), label, goals, new_goals,
               Sources(recent[:K], a.tolist(), i.tolist(), n.tolist(), r.tolist()))


def calibrate(rows):
    by_group = {label: defaultdict(list) for label in SEGMENTS}
    for _, label, goals, new_goals, sources in rows:
        # All methods use the same regional fallback at zero history.
        for params in (GRID if label != "0" else (REGION,)):
            by_group[label][params].append(user_score(take_candidates(sources, params), goals, new_goals))
    return {label: {params: summarize(scores) for params, scores in settings.items()}
            for label, settings in by_group.items() if settings}


def total_reserved(params):
    return params.recent + params.als + params.item2vec + params.item2vec_novel


def pick_policies(validation):
    policies = defaultdict(dict)
    families = {
        "hybrid": (lambda p: True, "recall@200"),
        "hybrid_without_item2vec": (lambda p: p.item2vec == p.item2vec_novel == 0, "recall@200"),
        "hybrid_without_recent": (lambda p: p.recent == 0, "recall@200"),
        "hybrid_als_region_only": (lambda p: p.recent == p.item2vec == p.item2vec_novel == 0, "recall@200"),
        "hybrid_for_novelty": (lambda p: True, "recall_new_to_user@200"),
    }
    for policy, (eligible, objective) in families.items():
        for label, grid in validation.items():
            # Equal validation scores favor fewer reserved slots and then fixed grid order.
            policies[policy][label] = max(
                (params for params in grid if eligible(params)),
                key=lambda params: (grid[params][objective] or 0, -total_reserved(params)),
            )
    return dict(policies)


def evaluate(rows, policies, previous, predictions, name):
    scores = defaultdict(list)
    segmented = defaultdict(lambda: defaultdict(list))
    selected_users, selected_rankings = [], {key: [] for key in ("hybrid", "hybrid_for_novelty")}
    target_pairs = 0
    union_sizes, union_recall, union_novel_recall = [], [], []
    for user, label, goals, new_goals, sources in rows:
        target_pairs += len(goals)
        selected_users.append(user)
        recipes = {key: per_segment[label] for key, per_segment in policies.items()}
        recipes.update({
            "region_category": REGION,
            "als": ALS if label != "0" else REGION,
            "als_history_rule": ALS if label == "201+" else REGION,
            "recent_with_region_fallback": RECENT if label != "0" else REGION,
        })
        rankings = {params: take_candidates(sources, params) for params in dict.fromkeys(recipes.values())}
        union = set().union(*sources) if label != "0" else set(sources.region)
        union_sizes.append(len(union))
        union_recall.append(min(K, len(goals & union)) / len(goals))
        if new_goals:
            union_novel_recall.append(min(K, len(new_goals & union)) / len(new_goals))
        for method, params in recipes.items():
            candidates = rankings[params]
            item_score = user_score(candidates, goals, new_goals)
            scores[method].append(item_score)
            segmented[label][method].append(item_score)
            if method in selected_rankings:
                selected_rankings[method].append(candidates)
    models = {method: summarize(values) for method, values in scores.items()}
    baseline = previous["models"]
    if len(selected_users) != previous["users"] or target_pairs != previous["target_pairs"]:
        raise ValueError("Experiment changed the evaluation cohort")
    if sum(s.new_targets > 0 for s in scores["hybrid"]) != previous["users_with_new_targets"]:
        raise ValueError("Experiment changed the definition of novel targets")
    for key in ("region_category", "als", "als_history_rule"):
        for metric in ("recall@200", "recall_new_to_user@200", "hits", "hits_new_to_user"):
            if not isclose(models[key][metric], baseline[key][metric], abs_tol=1e-14):
                raise ValueError(f"Archived baseline does not match {key} {metric}")
    store_npz(predictions / f"hybrid_predictions_{name}.npz",
              users=np.asarray(selected_users, dtype=np.uint32),
              **{key: np.asarray(ranking, dtype=np.uint32) for key, ranking in selected_rankings.items()})
    return {
        "users": len(selected_users), "target_pairs": target_pairs,
        "users_with_new_targets": previous["users_with_new_targets"],
        "models": baseline | models,
        "segments": {
            label: {"users": len(values["hybrid"]),
                    "models": {key: summarize(group) for key, group in values.items()}}
            for label, values in segmented.items()
        },
        "hybrid_vs_prior_hybrid": paired_comparison(scores["hybrid"], scores["als_history_rule"]),
        "hybrid_novelty_vs_prior_hybrid": paired_comparison(
            [novel_score(s) for s in scores["hybrid_for_novelty"] if s.new_targets],
            [novel_score(s) for s in scores["als_history_rule"] if s.new_targets],
        ),
        "source_union_oracle": {
            "mean_candidates": float(np.mean(union_sizes)),
            "recall@200": float(np.mean(union_recall)),
            "recall_new_to_user@200": float(np.mean(union_novel_recall)),
        },
    }


def novel_score(score):
    return score._replace(recall=score.new_hits / score.new_targets)


def run(data, predictions, previous):
    validation = calibrate(rows_for_split(data, predictions, "validation", SPLITS["validation"]))
    policies = pick_policies(validation)
    for name, groups in policies.items():
        print(name, groups, flush=True)
    report = {
        "k": K, "history_source": "Most recent distinct items within 14 days",
        "source_order": list(Sources._fields),
        "selection": "Per history segment on April 1–7 only; ties favor fewer reserved slots",
        "policies": {name: {label: asdict(params) for label, params in groups.items()}
                     for name, groups in policies.items()},
        "validation_grid": {
            label: [{"quotas": asdict(params), **metrics} for params, metrics in results.items()]
            for label, results in validation.items()
        },
    }
    for name, cutoff in SPLITS.items():
        print(f"Evaluating {name} with frozen policies", flush=True)
        part = evaluate(rows_for_split(data, predictions, name, cutoff), policies, previous[name], predictions, name)
        report[name] = {"cutoff": cutoff.isoformat(), **part}
        print({key: row["recall@200"] for key, row in part["models"].items()}, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--predictions", type=Path, default=HERE.parent / "work",
                        help="Directory containing the prior ALS and Item2Vec prediction archives")
    parser.add_argument("--previous", type=Path, default=HERE / "item2vec_results.json")
    parser.add_argument("--output", type=Path, default=HERE / "hybrid_retrieval_results.json")
    args = parser.parse_args()
    args.predictions.mkdir(parents=True, exist_ok=True)
    previous = json.loads(args.previous.read_text(encoding="utf-8"))
    report = run(args.data, args.predictions, previous)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
