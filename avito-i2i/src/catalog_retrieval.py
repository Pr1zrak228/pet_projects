"""Contrastive dual encoder, exact blocked dot products over each eligible market."""

import torch
from torch import nn
from torch.nn import functional as F

from pipeline_config import log, options, write

from batch import Batch

import numpy as np

from market_index import Markets, exactpos, folders

torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
N = 16


def stages(day):
    return max(day + 1, 4)


def qdata(b):
    h = torch.from_numpy(b.h.copy()).log1p()
    m = h[:, :, 0] > 0
    m[:, 0] = True
    return [torch.from_numpy(b.q.copy()).clamp_min(0).log1p(), h, m]


def xdata(f):
    a = torch.from_numpy(f.astype("f4", copy=True))
    n = a[..., 0]
    v = n + 1
    z = torch.stack(
        [
            (a[..., 2] + 0.5) / (n + 10),
            (a[..., 3] + 0.5) / (n + 12),
            (a[..., 8] + 0.2) / (a[..., 7] + 6),
            a[..., 4] / v,
            a[..., 11] / v,
            (a[..., 12] + 0.5) / (a[..., 11] + 12),
            a[..., 7] / v,
            a[..., 6] / v,
        ],
        dim=-1,
    )
    return torch.cat([a.log1p(), z], dim=-1)


def normalize(x, st):
    return ((x - st[0]) / st[1]).clamp(-4, 4)


class Towers(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(18, 16)
        self.pos = nn.Parameter(0.08 * torch.randn(1, 40, 16))
        self.enc = nn.TransformerEncoderLayer(
            16, 2, 32, 0.10, "gelu", batch_first=True, norm_first=True
        )
        self.buyer = nn.Sequential(
            nn.Linear(49 + 32, 48), nn.SiLU(), nn.Dropout(0.12), nn.Linear(48, 17)
        )
        self.item = nn.Sequential(nn.Linear(32, 40), nn.SiLU(), nn.Linear(40, 16))

    def user(self, q, h, m):
        a = self.enc(self.project(h) + self.pos, src_key_padding_mask=~m)
        vec = torch.cat([a[:, 0], (a * m[:, :, None]).sum(1) / m.sum(1)[:, None], q], dim=1)
        x = self.buyer(vec)
        return torch.cat([F.normalize(x[:, :16], dim=-1) * 6, x[:, 16:].clamp(-2, 4)], dim=-1)

    def forward(self, q, h, m, x, loc):
        u = self.user(q, h, m)
        return (u[:, :16, None] * self.item(x).transpose(1, 2)).sum(1) + u[:, 16:] * loc


def fit(a, start):
    torch.manual_seed(1861)
    rng = torch.Generator().manual_seed(2028)
    parts = []
    for d in range(7, start - 1, -1):
        b = Batch(d, a)
        with np.load(a.features / f"samples{d}.npz") as z:
            idx = z["q"]
            parts.append(
                [
                    *[x[idx] for x in qdata(b)],
                    torch.from_numpy(z["x"].astype("i4")),
                    torch.from_numpy(z["loc"].astype("f4")),
                    torch.from_numpy(z["mask"]),
                ]
            )
        del b
    q, h, m, raw, loc, mask = [torch.cat(x) for x in zip(*parts)]
    del parts

    def st(x):
        return x.mean(0), x.std(0).clamp_min(0.01)

    norm = [st(q), st(h[m]), st(xdata(raw[:, 1:10].numpy().reshape(-1, 24)))]
    q = normalize(q, norm[0])
    h = normalize(h, norm[1])
    x = normalize(xdata(raw.numpy()), norm[2])
    del raw
    model = Towers()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.02)
    losses = []
    for epoch in range(5):
        if epoch == 4:
            opt.param_groups[0]["lr"] = 0.001
        total = 0
        for ix in torch.randperm(len(q), generator=rng).split(256):
            pred = model(q[ix], h[ix], m[ix], x[ix], loc[ix]).masked_fill(~mask[ix], -1e5)
            target = torch.zeros(len(ix), dtype=torch.long)
            loss = 0.72 * F.cross_entropy(pred[:, :45], target) + 0.28 * F.cross_entropy(
                pred, target
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total += float(loss.detach()) * len(ix)
        losses.append(total / len(q))
    torch.save(
        dict(norm=norm, model=model.state_dict(), days=list(range(7, start - 1, -1))),
        a.models / f"catalog{start}.pt",
    )
    log("catalog fit", start, len(q), losses)
    write(
        a.models / f"catalog{start}.json",
        dict(train_days=list(range(7, start - 1, -1)), pairs=len(q), losses=losses),
    )


@torch.inference_mode()
def retrieve(a, d):
    fitinfo = torch.load(a.models / f"catalog{stages(d)}.pt", weights_only=True, map_location="cpu")
    assert min(fitinfo["days"]) > d
    model = Towers().eval()
    model.load_state_dict(fitinfo["model"])
    norm = fitinfo["norm"]
    s = Markets(a, d)
    q, h, m = qdata(s.b)
    q = normalize(q, norm[0])
    h = normalize(h, norm[1])
    users = torch.cat(
        [model.user(q[i : i + 384], h[i : i + 384], m[i : i + 384]) for i in range(0, len(q), 384)]
    )
    n = len(q)
    width = 132 + N
    ids = np.zeros((n, width), "i4")
    ids[:, :132] = s.b.ids
    ok = np.zeros((n, width), bool)
    ok[:, :132] = s.b.v
    scores = np.zeros((n, width), "f4")
    item = np.zeros((n, width, 24), "u2")
    same = np.zeros((n, width), bool)
    touch = np.zeros((n, N, 4), "i4")
    total = markets = active = 0
    for ii, part, allids in s.each():
        total += len(ii) * len(allids)
        markets += 1
        active += len(allids)
        v = torch.cat(
            [
                model.item(normalize(xdata(part["x"][i : i + 40000]), norm[2]))
                for i in range(0, len(allids), 40000)
            ]
        )
        loc = torch.from_numpy(part["l"].copy())
        # Additive location-match term is a sparse one-hot product. Every eligible item is scored.
        aloc = torch.from_numpy(s.aloc[ii])
        size = max(1, min(256, 3200000 // len(allids)))
        for start in range(0, len(ii), size):
            jj = ii[start : start + size]
            u = users[jj]
            vals = u[:, :16] @ v.T
            vals += (aloc[start : start + size, None] == loc[None, :]) * u[:, 16:]
            src = ids[jj, :132]
            old, present = exactpos(allids, src)
            assert (present | ~s.b.v[jj]).all()
            old = np.where(present, old, 0)
            r = np.arange(len(jj))[:, None]
            scores[jj, :132] = vals.numpy()[r, old]
            item[jj, :132] = part["x"][old]
            same[jj, :132] = part["l"][old] == s.aloc[jj, None]
            # Exclude all previous proposals, anchors and earlier first messages before top-k.
            vals.numpy()[r, old] = np.where(s.b.v[jj], -np.inf, vals.numpy()[r, old])
            # Reapply all exclusions, including padding collisions at index zero in small markets.
            vals.numpy()[np.broadcast_to(r, old.shape)[s.b.v[jj]], old[s.b.v[jj]]] = -np.inf
            for j, i in enumerate(jj):
                deny = np.array([s.q[i, 3], *s.illegal(i)], "i4")
                k, present = exactpos(allids, deny)
                vals.numpy()[j, k[present]] = -np.inf
            top = torch.topk(vals, min(N, len(allids)), dim=1, sorted=True)
            sel = top.indices.numpy()
            value = top.values.numpy()
            for j, i in enumerate(jj):
                mask = np.isfinite(value[j])
                oi = sel[j, mask]
                sc = value[j, mask]
                if len(oi) == 0:
                    continue
                perm = np.lexsort((allids[oi], -sc))
                oi = oi[perm]
                sl = slice(132, 132 + len(oi))
                idx = allids[oi]
                ids[i, sl] = idx
                ok[i, sl] = True
                scores[i, sl] = sc[perm]
                item[i, sl] = part["x"][oi]
                same[i, sl] = part["l"][oi] == s.aloc[i]
                for k, num in enumerate(idx):
                    if num in s.history[i]:
                        touch[i, k] = s.history[i][num]
    assert np.isfinite(scores).all()
    assert not ((ids == s.q[:, 3, None]) & ok).any()
    check = np.sort(np.where(ok, ids.astype("i8"), 2**32))
    assert not ((check[:, 1:] == check[:, :-1]) & (check[:, 1:] != 2**32)).any()
    np.savez(
        a.features / f"catalog_scores{d}.npz",
        ids=ids,
        ok=ok,
        score=scores,
        item=item,
        same=same,
        touch=touch,
    )
    write(
        a.results / f"coverage{d}.json",
        dict(
            day=d,
            trained_on=fitinfo["days"],
            rows=n,
            markets=markets,
            items=active,
            pairs=total,
            new=int(ok[:, 132:].sum()),
        ),
    )
    log("exact retrieval", d, n, markets, active, total, int(ok[:, 132:].sum()))


if __name__ == "__main__":
    p = folders(options())
    p.add_argument("mode", choices=["fit", "early", "main", "test"])
    a = p.parse_args()
    if a.mode == "fit":
        for i in [7, 6, 5, 4]:
            fit(a, i)
    else:
        for d in {"early": [6, 5, 4], "main": [3, 2, 1], "test": [0]}[a.mode]:
            retrieve(a, d)
