"""Shared binary group decoder."""

import numpy as np

L = 16
HIST = 32
BASE = 205
TAIL = L * 3
HEADER = 8 + L * HIST
WIDTH = 2 + BASE + TAIL


def batches(stream, extra=0):
    """Binary groups from engine compiled with -DSEQUENCE."""
    width = WIDTH + extra
    rest = b""
    while True:
        chunk = stream.read(24 * 1024**2)
        if not chunk:
            if rest:
                raise ValueError("Truncated candidate block")
            return
        a = np.frombuffer(rest + chunk, dtype="<i4")
        start = 0
        meta = []
        tokens = []
        rows = []
        while start + HEADER <= len(a):
            h = tuple(map(int, a[start : start + 8]))
            n = h[-1]
            assert 0 <= n <= (424 if extra else 360)
            end = start + HEADER + width * n
            if end > len(a):
                break
            meta.append(h)
            tokens.append(a[start + 8 : start + HEADER].view("f4").reshape(L, HIST))
            rows.append(a[start + HEADER : end].reshape(n, width))
            start = end
        rest = a[start:].tobytes()
        if meta:
            yield meta, np.stack(tokens), np.concatenate(rows)
