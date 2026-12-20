"""Cross-region residual, gated experts and a supervised dual encoder on a fixed graph pool."""

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn

import lightgbm as lgb
import numpy as np
from corrections import adjustments, ordering
from make_scores import take
from scipy.optimize import brentq
from scipy.special import expit, logsumexp

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def load(path):
    return json.loads(path.read_text())


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def say(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


class Day:
    def __init__(self, d, args, targets=False):
        self.day = d
        base = args.cache / f"data/scores{d}.npz"
        use = args.matched / f"data/scores{d}.npz" if d in [5, 4] else base
        with np.load(use) as z:
            self.v, self.m, self.ids = z["v"], z["m"], z["ids"]
            if targets:
                assert d > 0
                self.y = z["y"]
                assert not self.y[~self.v].any()
            b, delta, _ = adjustments(None, z["s"], self.v, None, d, 1, "SP")
            self.sp = b + delta["S"]
            self.orig = ordering(b, delta, self.v, "SP")
            assert (self.m[:, 0] == d).all()
        qn, itn = [s.split() for s in (args.data / "fields.txt").read_text().splitlines()]
        assert (len(qn), len(itn)) == (49, 69)
        rows = np.fromfile(args.data / f"q{d}.bin", dtype="<i4").reshape(-1, 105)
        assert np.array_equal(rows[:, 2:4], self.m[:, 3:5])
        assert np.array_equal(rows[:, 4], self.v.sum(axis=1))
        x = np.memmap(args.data / f"features{d}.bin", dtype="<f4", mode="r").reshape(
            len(self.m), 49 + 100 * 69
        )
        self.q = x[:, :49]
        f = x[:, 49:].reshape(-1, 100, 69)
        if use != base:
            with np.load(base) as z:
                assert np.array_equal(self.m, z["m"]) and np.array_equal(z["ids"], rows[:, 5:])
                # Invalid padding and a potential real item with ID zero are distinct.
                src = np.where(self.v, rows[:, 5:].astype("i8"), 2**32)
                dst = np.where(self.v, self.ids.astype("i8"), 2**32)
                ix = take(
                    src.argsort(kind="stable"), dst.argsort(kind="stable").argsort(kind="stable")
                )
                assert np.array_equal(take(src, ix), dst)
                if targets:
                    assert np.array_equal(take(z["y"], ix), self.y)
                f = take(f, ix)
        else:
            assert np.array_equal(rows[:, 5:], self.ids)
        self.f = f
        # Reconstruction requires a recent local view. Real requests may have zero local events.
        assert (self.q[:, 0] >= (1 if d else 0)).all() and np.isfinite(self.sp).all()

    def offset(self):
        a = np.where(self.v, self.sp, -1e4)
        return a - logsumexp(a, axis=1, keepdims=True)

    def tree(self, idx, local):
        # The same 15 conditioning variables in both control and cross model.
        i, j = np.nonzero(idx)
        x = self.f[i, j]
        q = self.q[i]
        localx = [q[:, [0, 1, 2, 3, 5, 7, 19]], x[:, [0, 10, 14, 15, 19, 20, 21, 22]]]
        if local:
            return np.column_stack(localx)
        mass = x[:, 37] + 1.0e-4
        ratio = np.column_stack(
            [
                x[:, 36] / (x[:, 0] + 1.0),
                x[:, 36] / (q[:, 24] + 1.0),
                x[:, 36] / np.sqrt(x[:, 27] + 1),
                x[:, 37] / (x[:, 27] + 1),
                x[:, 40] / (x[:, 29] + 1),
                x[:, 40] / (x[:, 3] + 1),
                x[:, 37] / (x[:, 0] + 1),
                x[:, 39] / np.sqrt(q[:, 24] + 1),
                x[:, 45] / mass,
                x[:, 40] / mass,
                x[:, 44] / mass,
                x[:, 38] / mass,
                (q[:, 26] + 0.25) / (q[:, 24] + 4),
                q[:, 25] / (q[:, 24] + 1),
                (x[:, 54] + 1) / (q[:, 24] + 1),
                q[:, 31] - q[:, 7],
            ]
        )
        return np.column_stack([*localx, q[:, 24:], x[:, 27:], ratio]).astype("f4", copy=False)


def fit_trees(args, folder, days):
    stats = {}
    for local in (False, True):
        records = []
        for d in days:
            a = Day(d, args, True)
            # First 32 and a uniform sample of deeper rows. Sampling is independent of labels.
            pick = a.v & (
                (np.arange(100) < 32) | (np.random.default_rng(712 + d).random(a.v.shape) < 0.15)
            )
            records.append((a.tree(pick, local), a.y[pick], a.offset()[pick]))
            del a
        X, y, p = [np.concatenate(t) for t in zip(*records)]
        del records
        bias = brentq(
            lambda z, offset=p, positives=int(y.sum()): expit(offset + z).sum() - positives,
            -20.0,
            20.0,
        )
        params = dict(
            objective="binary",
            boost_from_average=False,
            learning_rate=0.054,
            num_threads=args.threads,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
            lambda_l2=8.0,
            max_bin=63,
            min_data_in_leaf=220,
            num_leaves=12,
            seed=221,
            feature_fraction=0.80,
        )
        name = "control" if local else "cross"
        data = lgb.Dataset(X, label=y, init_score=p + bias)
        model = lgb.train(params, data, num_boost_round=85)
        model.save_model(str(folder / (name + ".txt")))
        stats[name] = dict(
            days=days, rows=len(y), hits=int(y.sum()), bias=float(bias), fields=X.shape[1]
        )
        say(name, stats[name])
        del data, model, X, y, p
        gc.collect()
    dump(folder / "trees.json", stats)


def transform(u):
    return np.log1p(u.clip(0)).astype("f4", copy=False)


def neural_inputs(a, s):
    # Neither tower uses IDs, outside-region history, pair matching or ranking.
    z = a.q[s, :24]
    f = a.f[s, :, :27]
    n = z[:, 0] + 1
    q = np.column_stack(
        [z, z[:, 1:6] / n[:, None], z[:, 21] / (z[:, 20] + 5), z[:, 22] / (z[:, 20] + 5)]
    )
    x = f[:, :, :19]
    item = np.concatenate(
        [
            x,
            np.stack(
                [
                    (x[:, :, 8] + 0.1) / (x[:, :, 7] + 3),
                    (x[:, :, 3] + 0.1) / (x[:, :, 0] + 3),
                    x[:, :, 13] / (x[:, :, 3] + 1),
                    (x[:, :, 7] + 0.1) / (x[:, :, 0] + 1),
                ],
                -1,
            ),
        ],
        axis=-1,
    )
    pair = f[:, :, 19:27]
    seen = pair[:, :, 0]
    sparse = (z[:, 0:1] <= 3).astype("f4")
    gate = np.stack([seen, (1 - seen) * (1 - sparse), (1 - seen) * sparse], axis=-1)
    return [torch.from_numpy(transform(v)) for v in (q, item, pair)] + [torch.from_numpy(gate)]


def norm(x):
    m, s = x.float().mean(0), x.float().std(0, unbiased=False)
    return (m, s.clamp_min(0.025))


def normalize(t, stats):
    return [((x - m) / s).clamp(-5, 5) for x, (m, s) in zip(t, stats)] + [t[3]]


class Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(31 + 8, 12), nn.SiLU(), nn.Linear(12, 3))
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(62, 32),
                    nn.SiLU(),
                    nn.Dropout(0.15),
                    nn.Linear(32, 12),
                    nn.SiLU(),
                    nn.Linear(12, 1),
                )
                for _ in range(3)
            ]
        )

    def forward(self, q, item, pair, prior):
        ctx = torch.cat((q[:, None, :].expand(-1, item.size(1), -1), pair), dim=-1)
        w = torch.softmax(self.gate(ctx) + 2.5 * prior, dim=-1)
        full = torch.cat([ctx, item], dim=-1)
        return (w * torch.cat([e(full) for e in self.experts], dim=-1)).sum(-1)


class Towers(nn.Module):
    def __init__(self):
        super().__init__()

        def branch(n):
            return nn.Sequential(
                nn.Linear(n, 40), nn.SiLU(), nn.Dropout(0.1), nn.Linear(40, 16), nn.Tanh()
            )

        self.buyer = branch(31)
        self.listing = branch(23)

    def forward(self, q, item, *unused):
        return torch.bmm(self.listing(item), self.buyer(q).unsqueeze(-1)).squeeze(-1) * 0.5


def fit_nn(args, folder, days):
    records = []
    for d in days:
        a = Day(d, args, True)
        keep = (a.y.sum(1) > 0) & (a.y.sum(1) < a.v.sum(1))
        # Use all available graph candidates, including hard negatives.
        records.append(
            [
                *neural_inputs(a, keep),
                torch.from_numpy(a.offset()[keep].astype("f4")),
                torch.from_numpy(a.y[keep].astype("f4")),
                torch.from_numpy(a.v[keep]),
            ]
        )
        del a
    t = [torch.cat(x) for x in zip(*records)]
    del records
    offset, y, v = t[-3:]
    stats = [norm(t[0]), norm(t[1][v]), norm(t[2][v])]
    tensors = normalize(t[:4], stats)
    del t
    torch.save(stats, folder / "norm.pt")
    target = y / y.sum(1, keepdim=True)
    results = dict(days=days, queries=len(y), hits=int(y.sum()), candidates=int(v.sum()))
    for name, cls in [("towers", Towers), ("moe", Experts)]:
        results[name] = []
        for seed in (183, 627):
            torch.manual_seed(seed)
            model = cls()
            opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
            gen = torch.Generator().manual_seed(seed + 29)
            losses = []
            for epoch in range(6):
                if epoch == 4:
                    opt.param_groups[0]["lr"] = 0.001
                loss_sum = 0.0
                for rows in torch.randperm(len(y), generator=gen).split(128):
                    pred = model(*(x[rows] for x in tensors))
                    logits = (offset[rows] + pred).masked_fill(~v[rows], -1.0e4)
                    ce = -(target[rows] * logits.log_softmax(dim=1)).sum(1).mean()
                    loss = ce + 0.015 * pred.square().mean()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    loss_sum += float(ce.detach()) * len(rows)
                losses.append(loss_sum / len(y))
            torch.save(model.state_dict(), folder / f"{name}{seed}.pt")
            results[name].append(dict(seed=seed, loss=losses))
            say(name, seed, losses)
    dump(folder / "training.json", results)


@torch.inference_mode()
def predict(a, folder, args, need="CMTO"):
    out = {}
    for key, name in [("C", "cross"), ("O", "control")]:
        if key not in need:
            continue
        model = lgb.Booster(model_file=str(folder / (name + ".txt")))
        out[key] = np.zeros(a.v.shape, "f4")
        for k in range(0, len(a.m), 1800):
            s = slice(k, k + 1800)
            mask = np.zeros_like(a.v)
            mask[s] = a.v[s]
            out[key][mask] = model.predict(
                a.tree(mask, key == "O"), raw_score=True, num_threads=args.threads
            )
    stats = torch.load(folder / "norm.pt", map_location="cpu", weights_only=True)
    for key, name, cls in [("M", "moe", Experts), ("T", "towers", Towers)]:
        if key not in need:
            continue
        models = []
        for seed in (183, 627):
            net = cls()
            net.load_state_dict(
                torch.load(folder / f"{name}{seed}.pt", map_location="cpu", weights_only=True)
            )
            models.append(net.eval())
        out[key] = np.zeros(a.v.shape, "f4")
        for k in range(0, len(a.m), 256):
            s = slice(k, k + 256)
            x = normalize(neural_inputs(a, s), stats)
            out[key][s] = torch.stack([net(*x) for net in models]).mean(0).numpy()
    for x in out.values():
        x[~a.v] = 0
        assert np.isfinite(x).all()
    return out


def fit(args, stage):
    folder = args.models / stage
    folder.mkdir(exist_ok=True, parents=True)
    days = [7, 6] if stage == "pilot" else [7, 6, 5, 4]
    assert min(days) - 1 >= (5 if stage == "pilot" else 3)
    if args.action != "neural":
        fit_trees(args, folder, days)
    if args.action != "trees":
        fit_nn(args, folder, days)


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache/previous/base/graph"))
    p.add_argument("--matched", type=Path, default=Path("cache/previous/base/matched"))
    for name in ["data", "models", "results"]:
        p.add_argument("--" + name, type=Path, default=Path(name))
    p.add_argument("--threads", type=int, default=3)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("action", choices=["train", "trees", "neural"])
    p.add_argument("stage", choices=["pilot", "final"])
    args = p.parse_args()
    fit(args, args.stage)
