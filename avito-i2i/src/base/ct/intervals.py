"""Paired percentile bootstrap, sampling users jointly across cutoffs."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "core"))
from check_release import boot, read_queries


def main(res):
    m, k, y, _, _, _, _ = read_queries(res / "per_query.npz")
    with np.load(res / "per_query.npz") as z:
        r = z["extra"]
    info = json.loads((res / "metrics.json").read_text())
    key = json.loads((res / "decision.json").read_text())["challenger"]
    rows = {}
    for label, s in [
        ("all", m[:, 0] > 0),
        ("short", r[:, 0] <= 3),
        ("long", r[:, 0] > 3),
        ("outside", r[:, 1] > 0),
        ("local", r[:, 1] == 0),
    ]:
        rows[label] = {}
        codes = [key + "-SP"]
        if label == "all":
            codes += list(info["days"]["all"]["contrasts"]) + [
                "C-SP",
                "M-SP",
                "T-SP",
                "pilot_C-" + key,
            ]
        for c in codes:
            u, v = c.split("-")
            delta = y[s, k.index(u)] - y[s, k.index(v)]
            rows[label][c] = dict(delta=float(delta.mean()), ci95=boot(m[s, 2], delta))
            print(label, c, rows[label][c])
    np.testing.assert_allclose(
        rows["all"][key + "-SP"]["ci95"], info["days"]["all"]["ci95"], atol=2.0e-14, rtol=0
    )
    (res / "intervals.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    main(p.parse_args().results)
