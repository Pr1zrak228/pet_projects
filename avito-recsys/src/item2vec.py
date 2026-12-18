"""Session-based Item2Vec trained on the 14 days preceding a cutoff."""

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import duckdb
import faiss
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec
import numpy as np
from threadpoolctl import threadpool_limits

from baseline import avito_timestamp
from personalized_baseline import HISTORY, K


SESSION_GAP_MINUTES = 30
MIN_USERS_PER_ITEM = 2
RECENT_ITEMS = 10
HALF_LIFE = 3
PARAMETERS = dict(vector_size=64, sg=1, window=5, negative=5, sample=0,
                  min_count=1, epochs=5, workers=5, seed=42)


def history_bounds(cutoff):
    return avito_timestamp(cutoff - HISTORY), avito_timestamp(cutoff)


class Sessions:
    def __init__(self, events, eligible):
        users, times, items = events["user_id"], events["timestamp"], events["item_id"]
        starts = np.empty(len(items), dtype=bool)
        starts[0] = True
        starts[1:] = (users[1:] != users[:-1]) | (np.diff(times) > SESSION_GAP_MINUTES * 60_000)
        session_ids = np.cumsum(starts, dtype=np.int32)
        valid = np.isin(items, eligible)
        items, session_ids = items[valid], session_ids[valid]
        if not len(items):
            raise ValueError("No training events for items with enough users")
        # Collapse adjacent repeated items, including repetitions exposed by vocabulary filtering.
        change = np.r_[True, (items[1:] != items[:-1]) | (session_ids[1:] != session_ids[:-1])]
        self.items = items[change]
        ids = session_ids[change]
        bounds = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]
        paired = np.diff(bounds) > 1
        self.starts, self.ends = bounds[:-1][paired], bounds[1:][paired]

    def __len__(self):
        return len(self.starts)

    def __iter__(self):
        for start, end in zip(self.starts, self.ends, strict=True):
            # Gensim's inner loop accepts up to 10,000 tokens per sentence.
            for offset in range(start, end, 10_000):
                yield self.items[offset:min(offset + 10_000, end)].tolist()


class TrainingLog(CallbackAny2Vec):
    def __init__(self):
        self.epoch = 0

    def on_epoch_begin(self, model):
        self.start = perf_counter()

    def on_epoch_end(self, model):
        self.epoch += 1
        print(f"Item2Vec epoch {self.epoch}/{model.epochs} in {perf_counter() - self.start:.1f}s", flush=True)


@dataclass
class Item2VecModel:
    item_ids: np.ndarray
    vectors: np.ndarray
    popular: np.ndarray

    def save(self, path):
        path = Path(path)
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, **vars(self))
        temporary.replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            return cls(**arrays)

    def profile(self, history):
        indices = np.searchsorted(self.item_ids, history)
        valid = (indices < len(self.item_ids)) & (self.item_ids[indices.clip(max=len(self.item_ids) - 1)] == history)
        recent = indices[valid][:RECENT_ITEMS]
        if not len(recent):
            return None
        weights = np.exp2(-np.arange(len(recent), dtype=np.float32) / HALF_LIFE)
        vector = weights @ self.vectors[recent]
        norm = np.linalg.norm(vector)
        return vector / norm if norm else None

    def rank(self, profiles, k):
        queries = np.ascontiguousarray(profiles, dtype=np.float32)
        _, neighbors = faiss.knn(queries, self.vectors, min(k, len(self.item_ids)),
                                metric=faiss.METRIC_INNER_PRODUCT)
        if np.any(neighbors < 0):
            raise ValueError("Incomplete Item2Vec ranking")
        return self.item_ids[neighbors]

    def recommend_both(self, histories, batch_size=2048):
        """histories contains distinct item IDs per user, most recent first."""
        faiss.omp_set_num_threads(PARAMETERS["workers"])
        regular = np.tile(self.popular[:K], (len(histories), 1))
        novel = np.empty_like(regular)
        warm = []
        profiles = []
        for row, history in enumerate(histories):
            profile = self.profile(history)
            if profile is None:
                novel[row] = fill_novel((), self.popular, set(history.tolist()))
            else:
                warm.append(row)
                profiles.append(profile)

        for start in range(0, len(warm), batch_size):
            rows, query_batch = warm[start:start + batch_size], profiles[start:start + batch_size]
            ranking = self.rank(query_batch, K + 80)
            retry = []
            visited_sets = [set(histories[row].tolist()) for row in rows]
            for i, (row, results, visited) in enumerate(zip(rows, ranking, visited_sets, strict=True)):
                regular[row] = results[:K] if len(results) >= K else fill_novel(results, self.popular, set())
                filtered = [item for item in results.tolist() if item not in visited]
                if len(filtered) >= K or len(results) == len(self.item_ids):
                    novel[row] = fill_novel(filtered, self.popular, visited)
                else:
                    retry.append(i)
            if retry:
                depth = K + max(len(visited_sets[i]) for i in retry)
                expanded = self.rank([query_batch[i] for i in retry], depth)
                for i, deeper in zip(retry, expanded, strict=True):
                    novel[rows[i]] = fill_novel(deeper, self.popular, visited_sets[i])
        return regular, novel, np.asarray(warm, dtype=np.int32)


def fill_novel(preferred, popular, visited):
    selected = dict.fromkeys(item for item in preferred if item not in visited)
    if len(selected) >= K:
        return list(selected)[:K]
    for item in popular[:K + len(visited)].tolist():
        if item not in visited:
            selected[item] = None
            if len(selected) == K:
                return list(selected)
    raise ValueError("History catalog has fewer than 200 eligible items")


def train(data, cutoff):
    path = str(data / "eval_user_events.pq")
    start, end = history_bounds(cutoff)
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET memory_limit='3GB'")
        counts = db.execute("""
            SELECT item_id, count(DISTINCT user_id) AS visitors
            FROM read_parquet(?) WHERE timestamp >= ? AND timestamp < ?
            GROUP BY item_id ORDER BY visitors DESC, item_id
        """, [path, start, end]).fetchnumpy()
        rows = db.execute("""
            SELECT user_id, timestamp, item_id FROM read_parquet(?)
            WHERE timestamp >= ? AND timestamp < ? ORDER BY user_id, timestamp, item_id
        """, [path, start, end]).fetchnumpy()
    if not len(rows["item_id"]) or len(counts["item_id"]) < K:
        raise ValueError("Not enough training history")
    visitors = counts["visitors"]
    eligible = counts["item_id"][visitors >= MIN_USERS_PER_ITEM]
    # Any user can be served with this fallback even after removing their entire history.
    user_starts = np.r_[0, np.flatnonzero(rows["user_id"][1:] != rows["user_id"][:-1]) + 1, len(rows["user_id"])]
    popular = counts["item_id"][:K + int(np.diff(user_starts).max())].copy()
    sessions = Sessions(rows, eligible)
    del rows, counts, visitors, eligible
    if not len(sessions):
        raise ValueError("No multi-item sessions after filtering")
    print(f"{cutoff}: {len(sessions):,} sessions, {int((sessions.ends - sessions.starts).sum()):,} tokens",
          flush=True)
    with threadpool_limits(limits=1, user_api="blas"):
        w2v = Word2Vec(sentences=sessions, **PARAMETERS, callbacks=[TrainingLog()])
    order = np.argsort(w2v.wv.index_to_key)
    items = np.asarray(w2v.wv.index_to_key, dtype=np.uint32)[order]
    vectors = np.ascontiguousarray(w2v.wv.vectors[order])
    faiss.normalize_L2(vectors)
    print(f"{cutoff}: {len(items):,} item embeddings", flush=True)
    return Item2VecModel(items, vectors, popular)
