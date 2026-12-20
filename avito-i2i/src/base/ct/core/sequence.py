"""Sequence branch. All context tokens precede a single prediction time."""

from pathlib import Path

import torch
from torch import nn

import numpy as np
from blockio import BASE, HIST, L


def inputs(meta, hist, rows):
    """Pair summaries for comparable MLPs with and without embeddings."""
    f = rows[:, 2 : 2 + BASE].view("f4")
    x = np.sign(f) * np.log1p(np.abs(f))
    lengths = [r[-1] for r in meta]
    tokens = np.repeat(hist[:, :, :4], lengths, axis=0)
    mask = tokens[:, :, 0]
    den = np.maximum(1, mask.sum(1))
    pairs = rows[:, 2 + BASE :].view("f4").reshape(-1, 3, L)
    cosine, co, location = pairs.transpose(1, 0, 2)
    summaries = []
    for a in [co, cosine]:
        fav = tokens[:, :, 2]
        msg = tokens[:, :, 3]
        summaries.extend(
            [
                a[:, 0],
                a.max(1),
                a.sum(1) / den,
                a[:, :4].max(1),
                (a * tokens[:, :, 1]).sum(1),
                (a * fav).sum(1) / (fav.sum(1) + 0.5),
                (a * msg).sum(1) / (msg.sum(1) + 0.5),
                (a * location).sum(1) / den,
                (a * co).sum(1) / (co.sum(1) + 0.1),
            ]
        )
    return np.column_stack([x, *summaries]), pairs


class ContactNet(nn.Module):
    """Three nested interventions. MLP, MLP+Item2Vec, sequence Transformer."""

    def __init__(self, kind="transformer"):
        super().__init__()
        self.kind = kind
        self.register_buffer("mean", torch.zeros(BASE + 18))
        self.register_buffer("scale", torch.ones(BASE + 18))
        self.local = nn.Sequential(
            nn.Linear(BASE + (9 if kind == "mlp" else 18), 80),
            nn.LayerNorm(80),
            nn.SiLU(),
            nn.Dropout(0.14),
            nn.Linear(80, 48),
            nn.SiLU(),
        )
        if kind == "transformer":
            self.proj = nn.Linear(HIST, 32)
            self.position = nn.Parameter(0.07 * torch.randn(1, L, 32))
            self.encoder = nn.TransformerEncoderLayer(
                d_model=32,
                nhead=4,
                dim_feedforward=64,
                dropout=0.10,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.kv = nn.Linear(32, 64)
            self.q = nn.Linear(48, 32)
            self.affinity = nn.Sequential(nn.Linear(3, 12), nn.SiLU(), nn.Linear(12, 4))
            self.norm = nn.LayerNorm(32)
        self.out = nn.Sequential(
            nn.Linear(48 + (44 if kind == "transformer" else 0), 32),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, x, hist, pairs):
        x = ((x - self.mean) * self.scale).clamp(-5, 5)
        local = self.local(x[:, :, :-9] if self.kind == "mlp" else x)
        if self.kind != "transformer":
            return self.out(local).squeeze(-1)
        batch, n, _ = local.shape
        valid = hist[:, :, 0] > 0
        # Fully cold users have a single zero placeholder, never an all-masked softmax.
        valid[:, 0] = True
        z = self.proj(hist) + self.position
        z = self.norm(self.encoder(z, src_key_padding_mask=~valid))
        k, v = self.kv(z).reshape(batch, L, 2, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q(local).reshape(batch, n, 4, 8).transpose(1, 2)
        weights = (q @ k.transpose(-1, -2)) * (8**-0.5)
        edge = pairs.transpose(-1, -2)
        weights = weights + self.affinity(edge).permute(0, 3, 1, 2)
        weights = weights.masked_fill(~valid[:, None, None, :], -10000.0).softmax(-1)
        context = (weights @ v).transpose(1, 2).reshape(batch, n, 32)
        pooled = (weights.transpose(1, 2) @ edge).reshape(batch, n, 12)
        return self.out(torch.cat((local, context, pooled), -1)).squeeze(-1)


def load_net(path):
    cfg = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = ContactNet(cfg["kind"])
    model.load_state_dict(cfg["weights"])
    return model.eval()


@torch.no_grad()
def infer(model, features, hist, pairs, meta):
    sizes = np.array([r[-1] for r in meta])
    if not sizes.sum():
        return np.empty(0)
    cols = np.arange(sizes.max())[None, :]
    idx = (sizes.cumsum() - sizes)[:, None] + cols
    valid = cols < sizes[:, None]
    idx[~valid] = 0
    out = model(
        torch.from_numpy(features[idx]), torch.from_numpy(hist), torch.from_numpy(pairs[idx])
    )
    return out.numpy()[valid]
