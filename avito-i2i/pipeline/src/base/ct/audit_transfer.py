"""Require identical feature bytes before/after discarding events >= cutoff."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit(data, cache, folder, output):
    info = {}
    for d in range(7, 0, -1):
        r = data / f"features{d}.bin"
        check = data / f"check{d}.bin"
        a, b = digest(r), digest(check)
        assert a == b
        base = json.loads((folder / f"audit{d}.json").read_text())
        assert base["changed_queries"] == 0 and base["cutoff_seconds"] == -d * 86400
        with np.load(cache / f"data/scores{d}.npz") as z:
            x, v = z["x"], z["v"][:, :30]
        rows = np.memmap(r, dtype="<f4", mode="r").reshape(len(x), 49 + 6900)
        assert np.array_equal(rows[:, 0], x[:, 0, 41])
        seen = rows[:, 49:].reshape(-1, 100, 69)[:, :30, 19]
        assert np.array_equal(seen[v], x[:, :, 0][v])
        assert base["queries"] == len(rows)
        info[str(d)] = dict(
            before=a,
            after=b,
            changed_queries=0,
            queries=len(rows),
            bytes=r.stat().st_size,
            cutoff=-d * 86400,
            local_seen_checked=int(v.sum()),
            graph_rows=base["candidate_rows"],
        )
    output.write_text(json.dumps(info, indent=2) + "\n")
    print("Same fields and local alignment", sum(k["queries"] for k in info.values()), "queries")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("data", "cache", "folder", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    audit(a.data, a.cache, a.folder, a.output)
