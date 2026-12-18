"""Diversify the CatBoost top-20 without changing the 200-candidate pool."""

import argparse
from dataclasses import asdict, dataclass
from itertools import islice, repeat
import json
from pathlib import Path

import duckdb
import numpy as np

from compare_ranker import AT, compare_metric, ndcg, read_data
from hybrid_retrieval import store_npz
from personalized_baseline import HERE, HISTORY_GROUPS
from ranker_features import FEATURES, POOLS


UNKNOWN = -1
FIXED_CAPS = (2, 3, 4, 5, 6, 8, 10, 12, 16)
ADAPTIVE_STRENGTHS = (0.5, 0.85)
HISTORY_SHRINKAGE = 20
MAX_VALIDATION_LOSS = 0.02


@dataclass(frozen=True)
class Policy:
    cap: int
    strength: float = 0.0


@dataclass
class RankedPool:
    items: np.ndarray
    users: np.ndarray
    categories: np.ndarray
    affinity: np.ndarray
    seen: np.ndarray
    labels: np.ndarray
    lengths: np.ndarray
    goals: np.ndarray
    novel_goals: np.ndarray


def limited_positions(categories, limits, size=AT):
    """Keep score order among admissible items and backfill if limits block a full list."""
    counts, chosen, skipped = {}, [], []
    for index, (category, cap) in enumerate(zip(categories, limits)):
        current = counts.get(category, 0)
        if current < cap:
            chosen.append(index)
            counts[category] = current + 1
            if len(chosen) == size:
                return chosen, 0
        else:
            skipped.append(index)
    need = size - len(chosen)
    if len(skipped) < need:
        raise ValueError("Candidate pool is smaller than the requested slate")
    chosen.extend(islice(skipped, need))
    return chosen, need


def adaptive_caps(affinity, lengths, policy):
    """Pull each cap toward that category's share as the user history grows."""
    trust = lengths.astype(np.float32) / (lengths + HISTORY_SHRINKAGE)
    caps = policy.cap + (policy.strength * trust[:, None]) * (AT * affinity - policy.cap)
    lower, upper = max(1, (policy.cap + 1) // 2), min(AT, 2 * policy.cap)
    return np.clip(np.floor(caps + 0.5), lower, upper).astype(np.uint8)


def apply_policy(pool, policy):
    if policy is None:
        first = np.broadcast_to(np.arange(AT, dtype=np.int16), (len(pool.users), AT))
        return first, np.zeros(len(pool.users), dtype=np.uint8)
    caps = adaptive_caps(pool.affinity, pool.lengths, policy) if policy.strength else None
    result = np.empty((len(pool.users), AT), dtype=np.int16)
    refill = np.empty(len(pool.users), dtype=np.uint8)
    for j, categories in enumerate(pool.categories):
        limits = caps[j].tolist() if caps is not None else repeat(policy.cap)
        result[j], refill[j] = limited_positions(categories.tolist(), limits)
    return result, refill


def lookup_categories(path, items):
    item_ids = np.unique(items)
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='2GB'")
        db.register("ids", {"item_id": item_ids})
        tags = db.execute("""
            SELECT ids.item_id, coalesce(category_ext_y, -1) AS category
            FROM ids LEFT JOIN read_parquet(?) USING(item_id)
            ORDER BY ids.item_id
        """, [str(path)]).fetchnumpy()
    if not np.array_equal(tags["item_id"], item_ids):
        raise ValueError("Category lookup changed candidate IDs")
    return tags["category"][np.searchsorted(item_ids, items)].astype(np.int16)


def load_ranked_pool(workspace, features_path, split, name):
    x, meta = read_data(workspace, split, name)
    with np.load(workspace / f"catboost_predictions_{split}_{name}.npz", allow_pickle=False) as saved:
        if not np.array_equal(meta["users"], saved["users"]):
            raise ValueError("Ranker and candidate user IDs differ")
        order = np.argsort(-saved["scores"], axis=1, kind="stable")
        if not np.array_equal(order[:, :AT], saved["top_ranks"]):
            raise ValueError("Failed to reproduce the saved CatBoost order")

    def in_rank_order(values):
        return np.take_along_axis(values, order, axis=1)

    items = in_rank_order(meta["item_ids"])
    raw = x[:, FEATURES.index("category_affinity")].reshape(items.shape)
    affinity = in_rank_order(raw)
    return RankedPool(items, meta["users"], lookup_categories(features_path, items), affinity,
                      in_rank_order(meta["seen"]), in_rank_order(meta["labels"]),
                      meta["lengths"], meta["goal_counts"], meta["new_counts"])


def measures(pool, order):
    categories = np.sort(np.take_along_axis(pool.categories, order, axis=1), axis=1)
    distinct = (categories[:, 0] != UNKNOWN).astype(np.int16)
    distinct += ((categories[:, 1:] != categories[:, :-1]) & (categories[:, 1:] != UNKNOWN)).sum(axis=1)
    new_share = (~np.take_along_axis(pool.seen, order, axis=1)).mean(axis=1)
    return {
        "ndcg@20": ndcg(pool.labels, order, pool.goals),
        "categories": distinct,
        "new_share": new_share,
    }


def detail(pool, order, refill, base):
    individual = measures(pool, order)
    fresh = ndcg(pool.labels & ~pool.seen, order, pool.novel_goals)
    metrics = {key: float(values.mean()) for key, values in individual.items()}
    metrics["novel_ndcg@20"] = float(fresh[pool.novel_goals > 0].mean())
    metrics["refill_user_share"] = float(np.mean(refill > 0))
    metrics["refill_slots_per_user"] = float(refill.mean())
    if base is not None:
        everyone = np.ones(len(pool.users), dtype=bool)
        metrics["vs_catboost"] = {
            key: compare_metric(base[key], v, everyone) for key, v in individual.items()
        }
    segments = {}
    lower = -1
    for upper, label in HISTORY_GROUPS:
        mask = (pool.lengths > lower) & (pool.lengths <= upper)
        if mask.any():
            segments[label] = {"users": int(mask.sum()),
                               **{key: float(values[mask].mean()) for key, values in individual.items()}}
        lower = upper
    metrics["segments"] = segments
    return metrics


def tune(pool, base_ndcg):
    candidates = [Policy(cap) for cap in FIXED_CAPS]
    candidates.extend(Policy(cap, strength) for cap in FIXED_CAPS for strength in ADAPTIVE_STRENGTHS)
    grid = {}
    floor = base_ndcg * (1 - MAX_VALIDATION_LOSS)
    for candidate in candidates:
        order, refill = apply_policy(pool, candidate)
        scores = {key: float(values.mean()) for key, values in measures(pool, order).items()}
        grid[candidate] = {**scores, "within_loss_budget": scores["ndcg@20"] >= floor,
                           "refill_user_share": float(np.mean(refill > 0))}

    selected = {}
    for method, strength in (("fixed", False), ("adaptive", True)):
        family = {policy: row for policy, row in grid.items() if bool(policy.strength) == strength}
        feasible = [policy for policy, row in family.items() if row["within_loss_budget"]]
        if feasible:
            selected[method] = max(feasible, key=lambda p: (family[p]["categories"], family[p]["ndcg@20"]))
        else:
            selected[method] = max(family, key=lambda p: (family[p]["ndcg@20"], family[p]["categories"]))
    return selected, [{"params": asdict(p), **row} for p, row in grid.items()]


def evaluate(pool, policies, ranker_reference, save=None):
    plain, empty_refill = apply_policy(pool, None)
    reference = measures(pool, plain)
    original = detail(pool, plain, empty_refill, None)
    if not np.isclose(original["ndcg@20"], ranker_reference, rtol=0, atol=1e-13):
        raise ValueError("Original NDCG does not match CatBoostRanker evaluation")
    report = {"catboost": original}
    slates = {"catboost": np.take_along_axis(pool.items, plain, axis=1)}
    for name, policy in policies.items():
        indices, refill = apply_policy(pool, policy)
        report[name] = detail(pool, indices, refill, reference)
        slates[name] = np.take_along_axis(pool.items, indices, axis=1)
    if save:
        store_npz(save, users=pool.users, **slates)
    return report


def experiment(workspace, features_path, ranker_results):
    results = {
        "k": AT, "history_days": 14, "validation_ndcg_relative_loss_budget": MAX_VALIDATION_LOSS,
        "selection": "Maximize mean distinct categories within NDCG loss budget per pool on validation",
        "adaptive_cap": "round(cap + strength * n/(n+20) * (20*share - cap)); clip to [ceil(cap/2), min(20,2*cap)]",
        "fill_rule": "Backfill from skipped candidates by CatBoost score if limits leave fewer than 20",
        "pools": {},
    }
    for name in POOLS:
        val = load_ranked_pool(workspace, features_path, "validation", name)
        val_reference = ranker_results["pools"][name]["validation"]["all"]["reranked"]
        policies, grid = tune(val, val_reference)
        val_report = evaluate(val, policies, val_reference)
        del val
        print(name, "validation", {key: asdict(p) for key, p in policies.items()}, flush=True)
        test = load_ranked_pool(workspace, features_path, "test", name)
        test_reference = ranker_results["pools"][name]["test"]["all"]["reranked"]
        test_report = evaluate(test, policies, test_reference, workspace / f"diversified_test_{name}.npz")
        results["pools"][name] = {
            "selected": {key: asdict(p) for key, p in policies.items()},
            "validation_grid": grid, "validation": val_report, "test": test_report,
        }
        print(name, "test", {key: tuple(row[m] for m in ("ndcg@20", "categories", "new_share"))
                              for key, row in test_report.items()}, flush=True)
        del test
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=HERE.parent / "work")
    parser.add_argument("--item-features", type=Path, default=HERE / "data/item_features.parquet")
    parser.add_argument("--ranker-results", type=Path, default=HERE / "catboost_ranker_results.json")
    parser.add_argument("--output", type=Path, default=HERE / "diversification_results.json")
    args = parser.parse_args()
    previous = json.loads(args.ranker_results.read_text(encoding="utf-8"))
    result = experiment(args.workspace, args.item_features, previous)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)
