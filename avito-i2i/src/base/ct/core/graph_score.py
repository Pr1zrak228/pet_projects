"""Score validation/test snapshots. Keep per-request comparisons paired."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
from graph_fit import FIELDS, NAMES, VARIANTS, columns, matrix, sources

HERE = Path(__file__).resolve().parent


class Scorer:
    def __init__(self, root, day, codes, threads):
        import torch

        import lightgbm as lgb
        from cascade import load_head, load_model
        from sequence import load_net

        assert 0 <= day <= 3
        torch.set_num_threads(threads)
        self.codes = codes
        self.threads = threads
        path = {3: root / "early", 2: HERE / "development", 1: HERE, 0: HERE}[day]
        self.gate = load_model(path / "model.cbm")
        self.head = load_head(path / "model.cbm")
        self.net = load_net((path if day == 3 else HERE / "networks") / "item2vec.pt")
        self.cols = [self.gate.feature_names_.index(n) for n in FIELDS]
        self.models = []
        for code in codes:
            m = lgb.Booster(model_file=str(root / "models" / (code + ".txt")))
            assert m.feature_name() == [NAMES[j] for j in columns(code)]
            self.models.append((m, columns(code)))

    def predict(self, meta, hist, r):
        from blockio import BASE, WIDTH
        from cascade import raw_score
        from sequence import infer, inputs

        x = r[:, 2 : 2 + BASE].view("f4")
        ex = r[:, WIDTH:].view("f4")
        if not len(r):
            return np.empty((0, 5 + len(self.codes)))
        v, p = inputs(meta, hist, r[:, :WIDTH])
        g = raw_score(self.gate, x, self.threads)
        h = raw_score(self.head, x, self.threads)
        nn = infer(self.net, v, hist, p, meta)
        f = matrix(x, v[:, BASE:], ex, self.cols)
        # Columns target, membership, MLP, binary CatBoost, QuerySoftMax,
        # then raw LightGBM scores in VARIANTS order.
        scores = [r[:, 1], ex[:, 0], nn, g, h]
        for model, cols in self.models:
            scores.append(
                model.predict(
                    np.ascontiguousarray(f[:, cols]), raw_score=True, num_threads=self.threads
                )
            )
        a = np.column_stack(scores)
        assert np.isfinite(a).all()
        return a


def incumbent(scores, day):
    # Equal model-family weights on development cuts. Do not reuse the
    # coefficients chosen on -2 to predict earlier validation labels.
    gate = scores[..., 2]
    cat = scores[..., 3]
    head = scores[..., 4]
    if day in (0, 1):
        return gate, 0.35 * (0.375 * cat + 0.625 * head) + 0.65 * gate
    return gate, 0.5 * (0.5 * cat + 0.5 * head) + 0.5 * gate


def scale(x, base):
    # Querywise standard deviation on original candidates only.
    n = np.maximum(base.sum(axis=1, keepdims=True), 1)
    mean = (x * base).sum(axis=1, keepdims=True) / n
    return np.sqrt(np.square((x - mean) * base).sum(axis=1, keepdims=True) / n).clip(0.45)


def pack(meta, rows):
    meta = np.asarray(meta, dtype="i8")
    n = meta[:, -1]
    col = np.arange(n.max())[None, :]
    valid = col < n[:, None]
    idx = (np.cumsum(n) - n)[:, None] + col
    idx[~valid] = 0
    a = rows[idx]
    a[~valid] = 0
    return meta, a, idx


def ranks(a, day, code, idx, wg, wh):
    src = a[:, :, 1].astype("i4")
    base = src == 1
    valid = (src & sources(code)) != 0
    gate, head = incumbent(a, day)
    if idx is not None:
        aux = a[:, :, idx]
        z = aux / scale(aux, base)
        gate = (1 - wg) * gate + wg * z * scale(gate, base)
        head = (1 - wh) * head + wh * z * scale(head, base)
    gate = np.where(valid, gate, -np.inf)
    keep = np.argsort(-gate, axis=1, kind="stable")[:, :100]
    top = np.take_along_axis(np.where(valid, head, -np.inf), keep, axis=1)
    return np.take_along_axis(keep, np.argsort(-top, axis=1, kind="stable"), axis=1)


def score(root, day, threads):
    from blockio import batches

    start = monotonic()
    scorer = Scorer(root, day, VARIANTS, threads)
    headers = []
    out = []
    with (root / f"data/{day}.bin").open("rb") as stream:
        for meta, hist, r in batches(stream, 13):
            assert all(m[0] == day for m in meta)
            headers.extend(meta)
            out.append(scorer.predict(meta, hist, r))
            if len(out) % 50 == 0:
                print(day, len(headers), "elapsed", round(monotonic() - start, 2), flush=True)
    assert scorer.gate.feature_names_ == (root / "data/features.txt").read_text().split()
    np.savez(
        root / f"data/scored{day}.npz",
        meta=np.asarray(headers),
        s=np.concatenate(out),
        codes=VARIANTS,
    )
    print("Scored", day, len(headers), "queries in", round(monotonic() - start, 2), flush=True)


def predict(root, dest, threads, config):
    import subprocess

    import polars as pl
    from blockio import batches

    start = monotonic()
    source = root / "cache/partitions"
    q = pl.read_csv(source / "requests.csv")
    users = q["user_id"].to_numpy()
    anchors = q["anchor_item_id"].to_numpy()
    preds = [None] * len(q)
    code, wg, wh = [config[k] for k in ("code", "gate", "head")]
    scorer = Scorer(root, 0, [code], threads)
    cmd = [
        str((root / "cache/graph").resolve()),
        str(source),
        str(root / "data"),
        "0",
        "0",
        "0",
        str(threads),
    ]
    done = 0
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for meta, hist, r in batches(proc.stdout, 13):
            m, a, idx = pack(meta, scorer.predict(meta, hist, r))
            order = ranks(a, 0, code, 5, wg, wh)
            for j, (day, gid, row, user, anchor, _, _, n) in enumerate(meta):
                assert (
                    day == 0
                    and users[row] == user
                    and anchors[row] == anchor
                    and preds[row] is None
                )
                row_order = order[j]
                valid = row_order[(a[j, row_order, 1].astype("i4") & sources(code)) != 0]
                chosen = r[idx[j, valid[:10]], 0]
                preds[row] = " ".join(map(str, chosen))
            done += len(meta)
            if done // 5000 != (done - len(meta)) // 5000:
                print(done, "requests", round(monotonic() - start, 2), flush=True)
        if proc.wait() != 0:
            raise RuntimeError("C++ extraction failed")
    assert done == len(q) and all(v is not None for v in preds)
    assert scorer.gate.feature_names_ == (root / "data/features.txt").read_text().split()
    dest.mkdir(exist_ok=True, parents=True)
    q.select("request_id").with_columns(pl.Series("item_ids", preds)).write_csv(
        dest / "answer.csv", quote_style="never"
    )
    print("Predicted", done, "requests", round(monotonic() - start, 2), "s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("day", type=int, choices=[0, 1, 2, 3])
    p.add_argument("--dest", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    if args.day:
        score(args.root, args.day, args.threads)
    else:
        predict(
            args.root, args.dest, args.threads, json.loads((args.root / "chosen.json").read_text())
        )
