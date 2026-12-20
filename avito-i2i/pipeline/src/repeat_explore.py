"""Repeat / Explore mixture with separate item experts and a learned user gate."""

import torch
from torch import nn
from torch.nn import functional as F

from pipeline_config import log, options, read, write

import numpy as np

from rank_features import Frame, L, dens, gety

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def tensors(f, rows):
    p = f.base[rows].astype("f4")
    seen = f.vis[rows]
    v = f.v[rows]
    mass = np.where(v, np.exp(p), 0.0)
    ps = (mass * seen).sum(1).clip(0.00001, 0.99999)
    q = f.q[rows]
    ii = np.arange(len(f.v))[rows]
    a = f.item[ii[:, None], f.perm[rows]]
    subset = a[
        :,
        :,
        [
            0,
            2,
            3,
            4,
            5,
            6,
            7,
            9,
            10,
            11,
            14,
            15,
            16,
            17,
            19,
            20,
            21,
            22,
            23,
            24,
            25,
            26,
            27,
            28,
            29,
            32,
            33,
            34,
            37,
            40,
        ],
    ]
    count = (seen & v).sum(1)
    q0 = dens(
        q[
            :,
            [
                0,
                1,
                2,
                3,
                4,
                5,
                7,
                8,
                9,
                16,
                17,
                18,
                19,
                20,
                24,
                25,
                26,
                28,
                29,
                31,
                32,
                41,
                42,
                45,
                46,
            ],
        ]
    )
    hist = f.b.h[rows]
    # Session/recency summary. No outcome fields enter the gate.
    recent = hist[:, :, 6] < 7200
    active = (hist[:, :, 0] > 0) & recent
    nq = np.column_stack(
        [
            q0,
            ps,
            np.log1p(count),
            np.where(seen & v, mass, 0).max(1),
            np.where(~seen & v, mass, 0).max(1),
            (mass * a[:, :, 21]).sum(1),
            -(p * mass).sum(1),
            np.log1p(active.sum(1)),
            np.log1p((active * hist[:, :, 5]).sum(1)),
            np.log1p((active * hist[:, :, 4]).sum(1)),
            np.log1p((active * hist[:, :, 1]).sum(1)),
        ]
    )
    x = np.concatenate(
        [dens(subset), p[:, :, None], np.log1p(f.rank[rows].astype("f4"))[:, :, None]], -1
    )
    return [torch.from_numpy(np.asarray(k, dtype="f4")) for k in [nq, x, p, seen, v]]


def norm(t):
    def st(x):
        return x.mean(0), x.std(0, unbiased=False).clamp_min(0.035)

    return [st(t[0]), st(t[1][t[4].bool()])]


def applynorm(t, st):
    for j, (mu, sd) in enumerate(st):
        t[j] = ((t[j] - mu) / sd).clip(-4, 4)
    return t


class RepeatNet(nn.Module):
    """Predict whether the buyer returns and rank items within each of the two groups."""

    def __init__(self, q, x):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(q, 24), nn.SiLU(), nn.Dropout(0.12), nn.Linear(24, 1))
        self.user = nn.Sequential(nn.Linear(q, 12), nn.SiLU())

        def expert():
            return nn.Sequential(
                nn.Linear(x + 12, 32),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(32, 10),
                nn.SiLU(),
                nn.Linear(10, 1),
            )

        self.repeat, self.explore = expert(), expert()

    def forward(self, q, x, p, seen, v):
        seen = seen.bool()
        v = v.bool()
        u = self.user(q)
        z = torch.cat([x, u[:, None, :].expand(-1, x.shape[1], -1)], -1)
        mr = v & seen
        me = v & ~seen

        def lse(r, m):
            return torch.logsumexp(r.masked_fill(~m, -10000.0), 1, keepdim=True)

        lp = lse(p, mr) - lse(p, me) + self.gate(q)
        r = p + self.repeat(z).squeeze(-1)
        e = p + self.explore(z).squeeze(-1)
        group = torch.where(seen, F.logsigmoid(lp), F.logsigmoid(-lp))
        items = torch.where(seen, r - lse(r, mr), e - lse(e, me))
        return (group + items).masked_fill(~v, -10000.0), group.masked_fill(~v, 0.0)


def fit(a, stage):
    cache = []
    for d in range(6, stage, -1):
        f = Frame(a, d)
        y = gety(a, d)[0][:, :L]
        keep = y.sum(1) > 0
        t = tensors(f, keep)
        cache.append(t + [torch.from_numpy(y[keep].astype("f4"))])
        del f
    t = [torch.cat(x) for x in zip(*cache)]
    del cache
    st = norm(t)
    applynorm(t, st)
    n = len(t[0])
    folder = a.models / f"meta{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    sizes = [t[0].shape[-1], t[1].shape[-1]]
    losses = []
    for seed in [122, 451]:
        torch.manual_seed(seed)
        g = torch.Generator().manual_seed(seed)
        model = RepeatNet(*sizes)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0028, weight_decay=0.035)
        hist = []
        for epoch in range(4):
            total = 0.0
            if epoch == 3:
                opt.param_groups[0]["lr"] = 0.001
            for idx in torch.randperm(n, generator=g).split(128):
                q, x, p, s, v, y = [a.index_select(0, idx) for a in t]
                target = y / y.sum(1, keepdim=True)
                out, group = model(q, x, p, s, v)
                loss = (
                    -(target * out).sum(1).mean()
                    + 0.018 * (((out - p).masked_fill(~v.bool(), 0.0)) ** 2).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                total += float(loss.detach()) * len(idx)
            hist.append(total / n)
        torch.save(
            dict(sizes=sizes, stats=st, model=model.state_dict()), folder / f"repeat{seed}.pt"
        )
        losses.append(hist)
        log("RepeatNet", stage, n, seed, hist)
    write(folder / "repeat.json", dict(days=list(range(6, stage, -1)), groups=n, loss=losses))


@torch.inference_mode()
def predict(a, stage, f):
    nets = []
    folder = a.models / f"meta{stage}"
    assert min(read(folder / "repeat.json")["days"]) > f.d
    for seed in (122, 451):
        z = torch.load(folder / f"repeat{seed}.pt", map_location="cpu", weights_only=True)
        net = RepeatNet(*z["sizes"])
        net.load_state_dict(z["model"])
        nets.append(net.eval())
    corr = np.zeros(f.v.shape, "f4")
    gate = corr.copy()
    for i in range(0, len(corr), 256):
        rows = slice(i, i + 256)
        q, x, p, s, v = applynorm(tensors(f, rows), z["stats"])
        modelout = [m(q, x, p, s, v) for m in nets]
        out = torch.stack([o for o, g in modelout]).mean(0).masked_fill(~v.bool(), -10000.0)
        out = out - torch.logsumexp(out, 1, keepdims=True)
        delta = (out - p).masked_fill(~v.bool(), 0.0)
        assert torch.isfinite(delta).all()
        corr[rows] = delta.numpy()
        prob = torch.where(
            s.bool(),
            (out.exp() * s).sum(1, keepdims=True),
            (out.exp() * (1 - s)).sum(1, keepdims=True),
        )
        old = torch.where(
            s.bool(),
            (p.exp() * s * v).sum(1, keepdims=True),
            (p.exp() * (1 - s) * v).sum(1, keepdims=True),
        )
        gate[rows] = ((prob.clamp_min(1e-8) / old.clamp_min(1e-8)).log() * v).numpy()
    return corr, gate


if __name__ == "__main__":
    a = options().parse_args()
    for d in [5, 4, 3]:
        fit(a, d)
