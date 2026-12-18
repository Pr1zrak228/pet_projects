"""Train a CatBoostRanker per candidate pool and compare the same top-200 IDs."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostRanker, Pool
import numpy as np

from hybrid_retrieval import store_npz
from personalized_baseline import HERE, HISTORY_GROUPS, K
from ranker_features import CUTOFFS, FEATURES, POOLS


AT = 20
DISCOUNT = 1 / np.log2(np.arange(2, AT + 2))
IDEAL = np.r_[0, np.cumsum(DISCOUNT)]
PARAMS = {
    "loss_function": "PairLogit:max_pairs=100", "eval_metric": "NDCG:top=20;type=Base",
    "iterations": 240, "depth": 6, "learning_rate": 0.12, "l2_leaf_reg": 6,
    "random_seed": 42, "thread_count": 5, "allow_writing_files": False,
}


def read_data(workspace, split, name):
    prefix = workspace / f"ranker_features_{split}_{name}"
    features = np.load(prefix.with_suffix(".npy"), mmap_mode="r", allow_pickle=False)
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as file:
        metadata = dict(file)
    if features.shape != (metadata["labels"].size, len(FEATURES)):
        raise ValueError("Feature and label dimensions differ")
    return features, metadata


def fit_pool(workspace, split, name):
    x, meta = read_data(workspace, split, name)
    informative = meta["labels"].any(axis=1) & ~meta["labels"].all(axis=1)
    groups = int(informative.sum())
    if not groups:
        raise ValueError("Pairwise learning requires at least one group with both labels")
    x = x.reshape(-1, K, len(FEATURES))[informative].reshape(-1, len(FEATURES))
    y = meta["labels"][informative].ravel().astype(np.float32)
    print(split, name, f"{groups:,} informative groups; {int(y.sum()):,} positive examples", flush=True)
    stats = {"groups": groups, "rows": len(y), "positives": int(y.sum())}
    return Pool(x, y, group_id=np.repeat(np.arange(groups), K),
                feature_names=list(FEATURES), thread_count=PARAMS["thread_count"]), stats


def ndcg(relevance, order, goal_counts):
    top = np.take_along_axis(relevance, order[:, :AT], axis=1)
    dcg = top @ DISCOUNT[:top.shape[1]]
    denominator = IDEAL[np.minimum(goal_counts, AT)]
    return np.divide(dcg, denominator, out=np.zeros_like(dcg), where=denominator != 0)


def compare_metric(base, reranked, eligible):
    base, reranked = base[eligible], reranked[eligible]
    diff = reranked - base
    if not len(diff):
        return None
    delta = float(diff.mean())
    half_width = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
    return {
        "users": len(diff),
        "original": float(base.mean()),
        "reranked": float(reranked.mean()),
        "delta": delta,
        "ci95": [delta - half_width, delta + half_width],
    }


def metrics(meta, scores, expected):
    y = meta["labels"]
    seen = meta["seen"]
    num_goals = meta["goal_counts"]
    num_new = meta["new_counts"]
    new_y = y & ~seen

    baseline_coverage = np.mean(y.sum(axis=1) / num_goals)
    novel_coverage = np.mean(new_y[num_new > 0].sum(axis=1) / num_new[num_new > 0])
    if not (np.isclose(baseline_coverage, expected["recall@200"], atol=1e-14, rtol=0)
            and np.isclose(novel_coverage, expected["recall_new_to_user@200"], atol=1e-14, rtol=0)):
        raise ValueError("Candidate coverage differs from the saved retrieval evaluation")

    original = np.broadcast_to(np.arange(K), y.shape)
    reranked = np.argsort(-scores, axis=1, kind="stable")
    original_novel = np.argsort(seen, axis=1, kind="stable")
    reranked_novel = np.argsort(np.where(seen, np.inf, -scores), axis=1, kind="stable")
    all_old, all_new = ndcg(y, original, num_goals), ndcg(y, reranked, num_goals)
    novel_old, novel_new = ndcg(new_y, original, num_new), ndcg(new_y, reranked, num_new)
    filtered_old = ndcg(new_y, original_novel, num_new)
    filtered_new = ndcg(new_y, reranked_novel, num_new)

    segments = {}
    lower = -1
    for upper, name in HISTORY_GROUPS:
        mask = (meta["lengths"] > lower) & (meta["lengths"] <= upper)
        segments[name] = {
            "all": compare_metric(all_old, all_new, mask),
            "novel_in_top20": compare_metric(novel_old, novel_new, mask & (num_new > 0)),
            "novel_only": compare_metric(filtered_old, filtered_new, mask & (num_new > 0)),
        }
        lower = upper
    return {
        "candidate_recall": float(baseline_coverage),
        "novel_candidate_recall": float(novel_coverage),
        "all": compare_metric(all_old, all_new, num_goals > 0),
        "novel_in_top20": compare_metric(novel_old, novel_new, num_new > 0),
        "novel_only": compare_metric(filtered_old, filtered_new, num_new > 0),
        "novel_slots_top20": {
            "original": float((~seen[:, :AT]).sum(axis=1).mean()),
            "reranked": float((~np.take_along_axis(seen, reranked[:, :AT], axis=1)).sum(axis=1).mean()),
        },
        "segments": segments,
    }, reranked[:, :AT], reranked_novel[:, :AT]


def experiment(workspace, out_dir, previous):
    report = {
        "cutoffs": {split: day.isoformat() for split, day in CUTOFFS.items()},
        "features": FEATURES, "at": AT, "parameters": PARAMS,
        "idcg": "All period contact targets for each user, including targets outside the candidate pool",
        "pools": {},
    }
    for name in POOLS:
        train, train_stats = fit_pool(workspace, "train", name)
        dev, dev_stats = fit_pool(workspace, "validation", name)
        model = CatBoostRanker(**PARAMS)
        model.fit(train, eval_set=dev, use_best_model=True, early_stopping_rounds=30, verbose=30)
        del train, dev
        model.save_model(str(out_dir / f"catboost_{name}.cbm"))
        part = {
            "training": train_stats, "validation_for_early_stopping": dev_stats,
            "trees": model.tree_count_, "best_iteration": model.get_best_iteration(),
        }
        for split in ("validation", "test"):
            x, meta = read_data(workspace, split, name)
            pool = Pool(x, feature_names=list(FEATURES), thread_count=PARAMS["thread_count"])
            raw = model.predict(pool, thread_count=PARAMS["thread_count"]).reshape(-1, K)
            del pool
            summary, top, novel_top = metrics(meta, raw, previous[split]["models"][name])
            part[split] = summary
            store_npz(workspace / f"catboost_predictions_{split}_{name}.npz",
                      users=meta["users"], scores=raw, top_ranks=top, novel_top_ranks=novel_top)
            print(name, split, {key: summary[key] for key in ("all", "novel_in_top20", "novel_only")}, flush=True)
        report["pools"][name] = part
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=HERE.parent / "work")
    parser.add_argument("--previous", type=Path, default=HERE / "hybrid_retrieval_results.json")
    parser.add_argument("--output", type=Path, default=HERE / "catboost_ranker_results.json")
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text(encoding="utf-8"))
    report = experiment(args.workspace, args.output.parent, previous)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
