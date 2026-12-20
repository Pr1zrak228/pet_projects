import argparse
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F
from torch import nn

import numpy as np
from blockio import BASE, HEADER, HIST, WIDTH, L
from sequence import ContactNet, inputs


def load(files, names):
    # First pass indexes query boundaries with no cross-thread ordering assumption.
    entries = []
    raws = []
    for filename in files:
        a = np.memmap(filename, mode="r", dtype="i4")
        raws.append(a)
        off = 0
        while off < len(a):
            meta = tuple(map(int, a[off : off + 8]))
            d, gid, _, u, _, rr, known, n = meta
            assert d >= 3 and 0 < n <= 360
            entries.append(((d, gid, u), meta, len(raws) - 1, off))
            off += HEADER + n * WIDTH
        assert off == len(a)
    entries.sort(key=lambda e: e[0])
    lengths = np.array([r[1][-1] for r in entries])
    total = lengths.sum()
    print(
        "training queries",
        len(entries),
        "rows",
        total,
        "min/max",
        lengths.min(),
        lengths.max(),
        flush=True,
    )
    features = np.empty((total, BASE + 18), "f4")
    hist = np.empty((len(entries), L, HIST), "f4")
    edge = np.empty((total, 3, L), "f4")
    labels = np.empty(total, "f4")
    coeff = np.empty(total, "f4")
    rank = names.index("retrieval_rank")
    start = 0
    for first in range(0, len(entries), 768):
        group = entries[first : first + 768]
        head = []
        rows = []
        for j, (_, m, file_index, off) in enumerate(group):
            a = raws[file_index]
            head.append(m)
            hist[first + j] = a[off + 8 : off + HEADER].view("f4").reshape(L, HIST)
            rows.append(a[off + HEADER : off + HEADER + m[-1] * WIDTH].reshape(m[-1], WIDTH))
        rows = np.concatenate(rows)
        f, p = inputs(head, hist[first : first + len(group)], rows)
        sl = slice(start, start + len(f))
        features[sl] = f
        edge[sl] = p
        labels[sl] = rows[:, 1]
        ranks = rows[:, 2 + rank].view("f4")
        coeff[sl] = np.log(np.where(ranks < 6, 1.0, np.where(ranks < 64, 8.0, 36.0)))
        start += len(f)
    assert start == total and np.isfinite(features).all()
    denom = np.add.reduceat(labels, np.r_[0, lengths.cumsum()[:-1]])
    assert (denom > 0).all()
    labels /= np.repeat(denom, lengths)
    return (*[torch.from_numpy(a) for a in (features, hist, edge, labels, coeff)], lengths)


def train(data, kind, output, epochs=6, seed=268):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, h, p, y, c, n = data
    offsets = n.cumsum() - n
    net = ContactNet(kind)
    net.mean.copy_(x.mean(0))
    net.scale.copy_(x.std(0).clamp(min=0.03).reciprocal())
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=0.012)
    batch = 256
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=0.003,
        epochs=epochs,
        steps_per_epoch=(len(n) + batch - 1) // batch,
        pct_start=0.12,
        div_factor=6.0,
    )
    tm = monotonic()
    for epoch in range(epochs):
        net.train()
        losses = []
        permutation = rng.permutation(len(n))
        for j in range(0, len(n), batch):
            sel = permutation[j : j + batch]
            col = np.arange(n[sel].max())[None, :]
            idx = offsets[sel, None] + col
            pad = col >= n[sel, None]
            idx[pad] = 0
            indices = torch.from_numpy(idx)
            pad = torch.from_numpy(pad)
            target = y[indices].masked_fill(pad, 0)
            opt.zero_grad(set_to_none=True)
            pred = net(x[indices], h[sel], p[indices])
            # Inverse inclusion correction in the sampled choice denominator.
            pred = (pred + c[indices]).masked_fill(pad, -10000.0)
            loss = -(target * F.log_softmax(pred, dim=1)).sum(1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            schedule.step()
            losses.append(loss.item())
        print(
            kind,
            epoch + 1,
            "loss",
            round(np.mean(losses), 5),
            "elapsed",
            round(monotonic() - tm, 1),
            flush=True,
        )
    net.eval()
    torch.save({"kind": kind, "weights": net.state_dict()}, output / (kind + ".pt"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", default=["mlp", "item2vec", "transformer"])
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    names = (args.files[0].parent / "features.txt").read_text().split()
    data = load(args.files, names)
    for kind in args.models:
        train(data, kind, args.destination, args.epochs)
