"""Read query-aligned batches and prune the retrieval pool before ranking."""

from pathlib import Path

import numpy as np
from catboost import CatBoost, CatBoostClassifier

MAX_POOL = 360
HEAD_WEIGHT = 0.625
KEEP = 100


def blocks(stream, width):
    tail = b""
    while True:
        buf = stream.read(32 * 1024**2)
        if not buf:
            if tail:
                raise RuntimeError("Truncated prediction stream")
            return
        raw = np.frombuffer(tail + buf, dtype="i4")
        off = 0
        queries = []
        rows = []
        while off + 8 <= len(raw):
            header = tuple(map(int, raw[off : off + 8]))
            n = header[-1]
            assert 0 <= n <= MAX_POOL
            end = off + 8 + n * width
            if end > len(raw):
                break
            queries.append(header)
            rows.append(raw[off + 8 : end].reshape(n, width))
            off = end
        tail = raw[off:].tobytes()
        if rows:
            yield queries, np.concatenate(rows)


def grouped_order(meta, scores, limit=KEEP):
    order = []
    offset = 0
    for m in meta:
        n = m[-1]
        order.append(offset + np.argsort(-scores[offset : offset + n], kind="stable")[:limit])
        offset += n
    assert offset == len(scores)
    return order


def load_model(path):
    model = CatBoostClassifier()
    model.load_model(str(path))
    return model


def raw_score(model, x, threads, ntree_end=0):
    if not len(x):
        return np.zeros(0)
    pred = model.predict(
        x, prediction_type="RawFormulaVal", thread_count=threads, ntree_end=ntree_end
    )
    assert np.isfinite(pred).all()
    return pred


def load_head(model_path):
    head = CatBoost()
    head.load_model(str(Path(model_path).with_name("head.cbm")))
    return head


def rank_batch(model, head, x, meta, threads):
    # All candidates are scored by the first model. The listwise model
    # evaluates only the surviving top 100 and cannot add any new item.
    gate = raw_score(model, x, threads)
    shortlist = grouped_order(meta, gate)
    chosen = np.concatenate(shortlist)
    second = raw_score(head, x[chosen], threads)
    scores = (1 - HEAD_WEIGHT) * gate[chosen] + HEAD_WEIGHT * second
    ranked = []
    off = 0
    for idx in shortlist:
        order = np.argsort(-scores[off : off + len(idx)], kind="stable")
        ranked.append(idx[order])
        off += len(idx)
    return shortlist, ranked
