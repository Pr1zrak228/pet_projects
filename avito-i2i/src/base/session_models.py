"""Five supervised heads for the four algorithm comparisons and shared controls."""

import torch
from torch import nn
from torch.nn import functional as F

from batch import Batch, P, S, argparser

import numpy as np
from make_scores import take
from transfer import dump, say

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
QIDX = [
    0,
    1,
    2,
    3,
    4,
    5,
    7,
    8,
    10,
    11,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    24,
    25,
    26,
    28,
    29,
    31,
    32,
    34,
    35,
    40,
    41,
    42,
    45,
    46,
    47,
]
LQ = len(QIDX)
LX = 44 + 11


def tensors(b, s, cols):
    a = b.raw[s]
    h = a["seq"].copy()
    x = take(a["item"], cols)
    p = take(a["pairs"], cols)
    q = b.q[s][:, QIDX].copy()
    v = take(b.v[s], cols)
    # All additional item ratios are computed on the event prefix.
    x[:, :, 29:] *= 100.0

    def f(i):
        return x[:, :, i]

    extra = np.stack(
        [
            f(3) / (f(0) + 2),
            f(7) / (f(6) + 2),
            f(17) / (f(16) + 2),
            f(16) / (f(0) + 1),
            f(26) / (f(0) + 1),
            f(26) / (f(16) + 1),
            f(27) / (f(26) + 1),
            f(33) / (f(29) + 0.1),
            f(32) / (f(29) + 0.1),
            f(37) / (f(29) + 0.1),
            cols >= 100,
        ],
        -1,
    )
    x = np.concatenate([x, extra], -1)
    mask = h[:, :, 0] > 0
    mask[:, 0] = True
    return [
        torch.from_numpy(w) for w in (np.log1p(q.clip(0)), np.log1p(h), np.log1p(x), mask, p, v)
    ]


def trainset(args, days):
    allparts = []
    for d in days:
        b = Batch(d, args)
        y = b.targets()
        # The training draw is shared among all arms. Keep top-8, all labels and
        # fill the remaining slots by sampling negatives without replacement.
        fixed = ((np.arange(P) < 8) | y.any(2)) & b.v
        n = fixed.sum(1)
        rng = np.random.default_rng(826 + d)
        k = 32
        # Rare large groups are processed in a second batch with all candidates.
        for rows, w in [(np.where(n < k)[0], k), (np.where(n >= k)[0], P)]:
            if len(rows) == 0:
                continue
            mask = b.v[rows]
            val = np.where(fixed[rows], -1.0, np.where(mask, rng.random(mask.shape), 3.0))
            ix = np.argsort(val, axis=1, kind="stable")[:, :w]
            weights = np.where(
                fixed[rows], 1.0, ((mask.sum(1) - n[rows]) / np.maximum(w - n[rows], 1))[:, None]
            )
            weights = take(weights, ix).astype("f4") * take(mask, ix)
            feats = tensors(b, rows, ix)
            lab = take(y[rows], ix)
            assert np.array_equal(lab.sum((0, 1)), y[rows].sum((0, 1)))
            allparts.append(
                (w, feats + [torch.from_numpy(lab.astype("f4")), torch.from_numpy(weights)])
            )
        del b, y
    sets = []
    for w in sorted(set(i for i, x in allparts)):
        sets.append([torch.cat(x) for x in zip(*[x for i, x in allparts if i == w])])
    return sets


def stats(t):
    q, h, x, m, p, v = t[:6]

    def pair(x):
        return x.mean(0), x.std(0, unbiased=False).clamp_min(0.018)

    return [pair(q), pair(h[m]), pair(x[v])]


def normalize(t, st):
    t[:3] = [((x - mean) / sd).clip(-5, 5) for x, (mean, sd) in zip(t[:3], st)]
    return t


def interactions(p):
    b = p[:, :, :, 1].int()
    return torch.stack(
        [
            p[:, :, :, 0].float() / 68.0,
            (b & 63).float() / 24.0,
            ((b & 64) != 0).float(),
            ((b & 128) != 0).float(),
        ],
        dim=-1,
    )


class Rank(nn.Module):
    def __init__(self, code):
        super().__init__()
        self.which = "D" if "D" in code else code
        use = self.which in ("R", "D")
        self.tower = nn.Sequential(nn.Linear(LX + LQ, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        if use:
            self.enc = nn.Linear(18, 16)
            self.k = nn.Linear(16, 12)
            self.q = nn.Linear(32, 12)
            self.value = nn.Linear(16, 12)
            if self.which == "R":
                self.pos = nn.Parameter(torch.randn(1, S, 16) * 0.07)
                self.tr = nn.TransformerEncoderLayer(
                    16,
                    2,
                    dim_feedforward=32,
                    dropout=0.06,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.bias = nn.Sequential(nn.Linear(4, 6), nn.SiLU(), nn.Linear(6, 1))
            else:
                # DIN local activation unit (candidate, key, product and pair attributes).
                self.match = nn.Linear(12, 4)
                self.att = nn.Sequential(nn.Linear(20, 12), nn.SiLU(), nn.Linear(12, 1))
        self.head = nn.Sequential(
            nn.Linear(32 + (32 if use else 0), 32),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 16),
            nn.SiLU(),
            nn.Linear(16, 4),
        )
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([-3.7, -4.2, -3.0, -4.2]))

    def forward(self, q, h, x, mask, p):
        a = self.tower(torch.cat([x, q[:, None].expand(-1, x.shape[1], -1)], -1))
        if self.which in ("R", "D"):
            pairs = interactions(p)
            u = self.enc(h)
            if self.which == "R":
                u = self.tr(u + self.pos, src_key_padding_mask=~mask)
            else:
                u = F.silu(u)
            key = self.k(u)
            query = self.q(a)
            if self.which == "R":
                logits = (query @ key.transpose(1, 2)) * 0.29 + self.bias(pairs).squeeze(-1)
            else:
                b = self.match(query)[:, :, None, :]
                c = self.match(key)[:, None, :, :]
                z = torch.cat(
                    [
                        b.expand(-1, -1, S, -1),
                        c.expand(-1, x.shape[1], -1, -1),
                        b * c,
                        torch.abs(b - c),
                        pairs,
                    ],
                    -1,
                )
                logits = self.att(z).squeeze(-1)
            att = torch.softmax(logits.masked_fill(~mask[:, None], -1e5), dim=-1)
            vec = att @ self.value(u)
            sim = (att.unsqueeze(-1) * pairs).sum(2)
            strongest = pairs.amax(2)
            a = torch.cat([a, vec, vec * query, sim, strongest], dim=-1)
        return self.head(a)


def train(args, stage):
    days = [7] if stage == "early" else [7, 6] if stage == "pilot" else [7, 6, 5, 4]
    folder = args.models / stage
    folder.mkdir(parents=True, exist_ok=True)
    sets = trainset(args, days)
    st = stats(sets[0])
    for t in sets:
        normalize(t, st)
    torch.save(st, folder / "standard.pt")
    summary = dict(
        days=days,
        queries=sum(len(t[0]) for t in sets),
        targets=sum((t[6].sum((0, 1)).long() for t in sets)).tolist(),
        losses={},
    )
    say("prepared", summary)
    for name in args.heads.split(","):
        torch.manual_seed(817)
        net = Rank(name)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0032, weight_decay=0.025)
        aux = "M" in name
        task = torch.tensor([1, 0.30, 0.20, 0.10] if aux else [1.0, 0, 0, 0])
        logs = []
        generator = torch.Generator().manual_seed(772)
        for epoch in range(6):
            net.train()
            if epoch == 4:
                opt.param_groups[0]["lr"] = 0.0011
            total = 0
            for t in sets:
                for idx in torch.randperm(len(t[0]), generator=generator).split(192):
                    q, h, x, m, p, v, y, w = [a.index_select(0, idx) for a in t]
                    raw = net(q, h, x, m, p)
                    bce = F.binary_cross_entropy_with_logits(raw, y, reduction="none")
                    obj = (bce * task * w.unsqueeze(-1)).sum() / len(idx)
                    # Within-query softmax with inverse inclusion weighting of sampled negatives.
                    logits = raw + (w.clamp_min(1).log())[:, :, None]
                    prob = F.log_softmax(logits.masked_fill(~v.unsqueeze(-1), -1e5), dim=1)
                    ce = -(y * prob).sum(1) / y.sum(1).clamp_min(1)
                    loss = obj + 0.8 * (ce * task).sum() / len(idx)
                    total += float(loss.detach()) * len(idx)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                    opt.step()
            logs.append(total / summary["queries"])
            say(stage, name, epoch, round(logs[-1], 5))
        torch.save(net.state_dict(), folder / f"{name}.pt")
        summary["losses"][name] = logs
        dump(folder / "train.json", summary)


@torch.inference_mode()
def estimate(b, folder, heads):
    st = torch.load(folder / "standard.pt", weights_only=True, map_location="cpu")
    models = {}
    for name in heads:
        net = Rank(name)
        net.load_state_dict(
            torch.load(folder / f"{name}.pt", weights_only=True, map_location="cpu")
        )
        models[name] = net.eval()
    out = {k: np.zeros(b.v.shape, "f4") for k in models}
    for i in range(0, len(b.v), 128):
        s = slice(i, i + 128)
        args = normalize(tensors(b, s, np.broadcast_to(np.arange(P), b.v[s].shape)), st)
        for name, model in models.items():
            out[name][s] = model(*args[:5])[:, :, 0].numpy()
    for val in out.values():
        assert np.isfinite(val).all()
    return out


if __name__ == "__main__":
    p = argparser()
    p.add_argument("stage", choices=["pilot", "final"])
    p.add_argument("--heads", default="B,M,R,D,DM")
    args = p.parse_args()
    train(args, args.stage)
