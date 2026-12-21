"""Export and verify ranked recommendations from a local offline run."""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


ROOT = Path(__file__).resolve().parent
TOP_K = 20


def load_answer(cache, pool, method):
    answer_path = cache / f"diversified_test_{pool}.npz"
    pool_path = cache / f"ranker_features_test_{pool}.npz"
    with (np.load(answer_path, allow_pickle=False) as answer,
          np.load(pool_path, allow_pickle=False) as candidate_pool):
        users = answer["users"]
        ranked = answer[method]
        candidates = candidate_pool["item_ids"]
        if users.ndim != 1 or not len(users) or not np.array_equal(users, candidate_pool["users"]):
            raise ValueError("Recommendation and candidate-pool users differ")
        if len(np.unique(users)) != len(users):
            raise ValueError("User IDs must be unique")
        if ranked.shape != (len(users), TOP_K) or candidates.shape != (len(users), 200):
            raise ValueError("Expected 20 ranked items from 200 candidates per user")
    if any(ids.dtype.kind not in "iu" or np.any(ids < 0) for ids in (users, ranked, candidates)):
        raise ValueError("Expected non-negative integer IDs")
    for user, slate, pool_items in zip(users.tolist(), ranked, candidates, strict=True):
        selected = set(slate.tolist())
        if len(selected) != TOP_K or not selected.issubset(pool_items.tolist()):
            raise ValueError(f"Invalid or out-of-pool recommendations for user {user}")
    return users, ranked


def write_answer(path, users, ranked):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                suffix=".part", delete=False, encoding="utf-8", newline="")
    temporary = Path(handle.name)
    try:
        with handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(("user_id", "answer"))
            for user, slate in zip(users, ranked, strict=True):
                writer.writerow((int(user), " ".join(map(str, slate.tolist()))))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/local")
    parser.add_argument("--pool", choices=("hybrid", "hybrid_for_novelty"), default="hybrid")
    parser.add_argument("--method", choices=("catboost", "fixed", "adaptive"), default="adaptive")
    parser.add_argument("--sample-users", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    users, ranked = load_answer(args.run_dir / "cache", args.pool, args.method)
    if args.sample_users is not None:
        if not 1 <= args.sample_users <= len(users):
            parser.error(f"--sample-users must be between 1 and {len(users)}")
        rows = np.linspace(0, len(users) - 1, args.sample_users, dtype=np.intp)
        users, ranked = users[rows], ranked[rows]
    output = args.output or args.run_dir / "answer.csv"
    write_answer(output, users, ranked)
    print(f"Verified and exported {len(users):,} users to {output}")


if __name__ == "__main__":
    main()
