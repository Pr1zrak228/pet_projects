"""Shared input paths, array helpers, hashes and CLI flags for the final ranking layer."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent

# Each older layer also has a standalone entry point and imports its sibling modules.
for s in ["base", "base/ct", "base/ct/core"]:
    sys.path.insert(0, str(ROOT / s))


def options():
    p = argparse.ArgumentParser()
    for k, d in [
        ("cache", "cache/previous/base/graph"),
        ("matched", "cache/previous/base/matched"),
        ("data", "cache/previous/base/features"),
        ("paths", "cache/previous/paths"),
        ("features", "data"),
        ("models", ROOT.parent / "models"),
        ("results", ROOT.parent / "results"),
    ]:
        p.add_argument("--" + k, type=Path, default=Path(d))
    p.add_argument("--threads", type=int, default=3)
    return p


def read(p):
    return json.loads(p.read_text())


def write(p, x):
    p.write_text(json.dumps(x, indent=2, ensure_ascii=False) + "\n")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def log(*x):
    print(time.strftime("%H:%M:%S"), *x, flush=True)


def pick(a, p):
    return a[np.arange(len(a))[:, None], p]
