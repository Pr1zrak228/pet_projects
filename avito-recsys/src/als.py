"""Implicit ALS for Avito listings. All public methods use the original IDs."""

from dataclasses import dataclass
from pathlib import Path

import duckdb
import faiss
import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from baseline import avito_timestamp
from personalized_baseline import HISTORY, K


PARAMS = dict(factors=64, iterations=12, regularization=0.1, random_state=42, num_threads=5)
EVENT_WEIGHT = 10.0
CONTACT_BONUS = 20.0


def build_matrix(data, cutoff):
    """Use only the 14 days preceding cutoff, retaining single-visitor items."""
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='2500MB'")
        pairs = db.execute("""
            SELECT user_id, item_id, count(*)::INTEGER AS n,
                   bool_or(eid IN (SELECT mapped_eid FROM read_csv(?, header=true))) AS contact
            FROM read_parquet(?)
            WHERE timestamp >= ? AND timestamp < ?
            GROUP BY user_id, item_id
        """, [str(data / "contact_eids.csv"), str(data / "eval_user_events.pq"),
              avito_timestamp(cutoff - HISTORY), avito_timestamp(cutoff)]).fetchnumpy()
    users, rows = np.unique(pairs["user_id"], return_inverse=True)
    items, cols = np.unique(pairs["item_id"], return_inverse=True)
    if len(items) < K:
        raise ValueError("Insufficient history to return 200 distinct listings")
    confidence = 1 + EVENT_WEIGHT * np.log1p(pairs["n"]) + CONTACT_BONUS * pairs["contact"]
    matrix = csr_matrix((confidence.astype(np.float32), (rows, cols)), shape=(len(users), len(items)))
    matrix.sort_indices()
    return matrix, users, items


@dataclass
class ALSModel:
    user_ids: np.ndarray
    item_ids: np.ndarray
    user_factors: np.ndarray
    item_factors: np.ndarray
    global_top: np.ndarray

    def save(self, path):
        path = Path(path)
        temp = path.with_suffix(".tmp.npz")
        np.savez(temp, **vars(self))
        temp.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**arrays)

    def recommend(self, users, batch_size=2048, progress=False):
        """Exact inner-product top-K. Seen items stay eligible, as in the baselines."""
        users = np.asarray(users)
        idx = np.searchsorted(self.user_ids, users)
        known = (idx < len(self.user_ids)) & (self.user_ids[idx.clip(max=len(self.user_ids)-1)] == users)
        result = np.tile(self.global_top, (len(users), 1))
        warm = np.flatnonzero(known)
        faiss.omp_set_num_threads(PARAMS["num_threads"])
        for start in range(0, len(warm), batch_size):
            subset = warm[start:start+batch_size]
            queries = self.user_factors[idx[subset]]
            scores, indices = faiss.knn(queries, self.item_factors, K, metric=faiss.METRIC_INNER_PRODUCT)
            if np.any(indices < 0) or not np.isfinite(scores).all():
                raise ValueError("Invalid ALS scores or incomplete candidate list")
            result[subset] = self.item_ids[indices]
            if progress:
                print(f"Scored {start+len(subset):,}/{len(warm):,} warm users", flush=True)
        return result


def train(data, cutoff):
    matrix, users, items = build_matrix(data, cutoff)
    print(f"{cutoff}: {len(users):,} users, {len(items):,} items, {matrix.nnz:,} pairs", flush=True)
    # np.unique ordered IDs ascending. A stable sort reproduces the popularity tie-break.
    visitors = np.bincount(matrix.indices, minlength=len(items))
    top = items[np.argsort(-visitors, kind="stable")[:K]]

    def log_epoch(epoch, seconds, loss):
        print(f"ALS {epoch + 1}/{PARAMS['iterations']} in {seconds:.1f}s", flush=True)

    with threadpool_limits(limits=1, user_api="blas"):
        als = AlternatingLeastSquares(**PARAMS)
        als.fit(matrix, show_progress=False, callback=log_epoch)
    return ALSModel(users, items, als.user_factors, als.item_factors, top)
