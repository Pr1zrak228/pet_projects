"""All model and feature inputs are isolated from outcomes."""

from pipeline_config import pick

from batch import Batch

import numpy as np
from select_policy import IDEAL_DCG

# The previous pool has 100 graph slots and 32 sequence slots. Retrieval adds 16.
L = 132
K = 148


def arrayfile(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def gety(a, d):
    assert d > 0
    y = arrayfile(a.features / f"goals{d}.npz")
    return y["y"], IDEAL_DCG[np.minimum(y["total"], 10)], y["total"]


def ranks(x, ok):
    return (-np.where(ok, x, -np.inf)).argsort(kind="stable").argsort(kind="stable").astype("i2")


def dens(v):
    return np.where(v > 0, np.log1p(v.clip(0)), 0).astype("f4")


class Frame:
    """Align baseline scores, history and new candidates using the same request permutation."""

    def __init__(self, a, d):
        self.b = b = Batch(d, a)
        self.d = d
        p = arrayfile(a.features / f"base{d}.npz")
        self.meta = p["meta"]
        self.q = b.q
        self.perm = p["perm"]
        self.net = p["net"]
        self.aux = p["aux"]
        self.fixed = p["fixed"]
        self.base = p["prior"]
        self.v = p["ok"]
        self.rank = ranks(self.base, self.v)
        self.vis = pick(b.raw["item"][:, :, 19], self.perm) > 0
        self.item = b.raw["item"]
        self.base_ids = p["ids"]
        assert np.array_equal(pick(b.ids, self.perm), self.base_ids)
        self.hi = np.sort(-self.base)[:, [0, 1, 2, 4, 9, 19]]
        self.a = a
        self.loaded = None

    def catalog(self):
        if self.loaded is None:
            c = arrayfile(self.a.features / f"catalog_scores{self.d}.npz")
            assert np.array_equal(self.b.ids, c["ids"][:, :L])
            seq = np.column_stack(
                [self.perm, np.broadcast_to(np.arange(L, K), (len(self.v), K - L))]
            )
            self.ids = pick(c["ids"], seq)
            self.ok = np.column_stack([self.v, c["ok"][:, L:]])
            self.cval = pick(c["score"], seq)
            self.crank = ranks(self.cval, self.ok)
            self.craw = c
            self.idx = seq
            self.loaded = True

    def stack(self):
        if hasattr(self, "votes"):
            return
        cols = []
        rs = []
        valid = self.v
        for a in [*self.net.transpose(2, 0, 1), *self.aux[:, :, :5].transpose(2, 0, 1)]:
            mask = valid[:, : a.shape[1]]
            x = np.pad(
                np.where(mask, a, -20.0), ((0, 0), (0, L - a.shape[1])), constant_values=-20.0
            )
            r = ranks(x, valid)
            cols.append(x)
            rs.append(r)
        self.sl = np.stack(cols, -1)
        self.rk = np.stack(rs, -1)
        self.marg = self.sl.max(1)
        self.votes = self.rk.argmin(-1)

    def feature(self, kind, i, j):
        q = self.q[i]
        if kind == "F":
            self.catalog()
            ix = self.idx[i, j]
            c = self.craw
            f = c["item"][i, ix].astype("f4")
            score = self.cval[i, j]
            n = f[:, 0] + 1
            v = f[:, 7] + 1
            return np.column_stack(
                [
                    f,
                    f[:, 1] / n,
                    f[:, 2] / n,
                    f[:, 3] / n,
                    f[:, 4] / n,
                    f[:, 5] / n,
                    f[:, 6] / v,
                    (f[:, 8] + 0.1) / (v + 2),
                    f[:, 11] / n,
                    (f[:, 12] + 0.2) / (f[:, 11] + 3),
                    f[:, 20] / n,
                    f[:, 21] / v,
                    f[:, 22] / n,
                    f[:, 23] / v,
                    score,
                    self.crank[i, j],
                    score - self.cval[i, 132],
                    c["same"][i, ix],
                    j >= L,
                    q[:, [0, 1, 2, 5, 7, 10, 11, 19, 20, 24, 25, 26, 29, 31, 40, 46]],
                ]
            ).astype("f4", copy=False)
        p = self.perm[i, j]
        x = self.item[i, p]
        s = self.base[i, j].astype("f4")
        head = self.hi[i].astype("f4")
        if kind == "S":
            self.stack()
            # Distinct raw OOF predictions, normalized within market/request.
            logits = self.sl[i, j]
            r = self.rk[i, j]
            c = self.aux[i, j.clip(max=99), 5:].copy()
            c[j >= 100] = 0
            return np.column_stack(
                [
                    logits,
                    r,
                    logits - self.marg[i],
                    c,
                    (r == 0).sum(1),
                    (r < 3).sum(1),
                    (r < 10).sum(1),
                    logits[:, :3].std(1),
                    logits[:, 3:7].std(1),
                    r.std(1),
                    s,
                    self.rank[i, j],
                    s + head[:, 0],
                    s + head[:, 4],
                    head,
                    head[:, 1] - head[:, 0],
                    head[:, 4] - head[:, 0],
                    j >= 100,
                    x[:, [0, 2, 3, 19, 20, 21, 22, 25, 26]],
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
                            16,
                            17,
                            18,
                            19,
                            20,
                            24,
                            25,
                            26,
                            29,
                            31,
                            40,
                            45,
                            46,
                        ],
                    ],
                ]
            ).astype("f4", copy=False)
        # Behavior-only branch. Baseline is a frozen offset, never a learned input.
        mass = x[:, 29] + 0.0001
        adj = x[:, 0] + 1
        aff = self.b.raw["pairs"][i, p]
        z = aff[:, :, 0].astype("f4") / 68.0
        bonus = (aff[:, :, 1] & 63).astype("f4") / 24.0
        recent = z[:, :5]
        return np.column_stack(
            [
                x,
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
                        10,
                        11,
                        12,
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
                        29,
                        31,
                        32,
                        40,
                        41,
                        42,
                        43,
                        45,
                        46,
                    ],
                ],
                x[:, 26] / adj,
                x[:, 27] / (x[:, 26] + 1),
                x[:, 31] / mass,
                x[:, 32] / mass,
                x[:, 33] / mass,
                x[:, 36] / mass,
                x[:, 39] / mass,
                x[:, 17] / (x[:, 16] + 1),
                x[:, 1] / adj,
                x[:, 4] / adj,
                z.sum(1),
                z.max(1),
                recent.sum(1),
                recent.max(1),
                bonus.sum(1),
                bonus.max(1),
                bonus[:, :5].sum(1),
                np.count_nonzero(z, axis=1),
                np.count_nonzero(bonus, axis=1),
                j >= 100,
            ]
        ).astype("f4", copy=False)

    def mask(self, kind):
        if kind == "F":
            self.catalog()
            return self.ok
        return self.v

    def baseline(self, kind):
        if kind == "F":
            return np.column_stack([self.base, np.full((len(self.v), 16), -7.0)])
        return self.base
