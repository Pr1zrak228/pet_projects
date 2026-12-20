"""Paired 10,000 draws by buyer for the main comparisons."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ct/core"))
from check_release import boot


def main(res):
    with np.load(res / "queries.npz") as z:
        b = z["topbits"]
        k = list(z["keys"])
        m = z["meta"]
    disc = np.log(2) / np.log(np.arange(2.0, 12.0))
    norm = np.cumsum(disc)[np.minimum(m[:, 3], 10) - 1]
    values = sum(((b >> i) & 1) * w for i, w in enumerate(disc)) / norm[:, None]
    info = json.loads((res / "metrics.json").read_text())["days"]["all"]
    trial = json.loads((res / "decision.json").read_text())["challenger"]
    results = {}
    for pair in [trial + "-CT", *info["contribution"]]:
        a, c = pair.split("-")
        delta = values[:, k.index(a)] - values[:, k.index(c)]
        results[pair] = dict(gain=float(delta.mean()), ci95=boot(m[:, 2], delta))
        if pair in info["contribution"]:
            assert abs(delta.mean() - info["contribution"][pair]) < 1e-14
        print(pair, results[pair], flush=True)
    (res / "intervals.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=HERE / "results")
    main(p.parse_args().results)
