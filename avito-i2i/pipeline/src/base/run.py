"""Run the frozen graph + CT + sequence release, or replay its chronological evaluation."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ct.graph_snapshot import check_snapshot

HERE = Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_text())


def call(*args):
    print("Running", *args, flush=True)
    t = time.monotonic()
    subprocess.run(list(map(str, args)), check=True)
    print("Seconds", round(time.monotonic() - t, 2), flush=True)


def py(name, *args):
    call(sys.executable, "-u", HERE / (name + ".py"), *args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--cache", type=Path, default=Path("cache_next"))
    p.add_argument("--out", type=Path, default=Path("prediction"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--validate", action="store_true")
    p.add_argument(
        "--train", action="store_true", help="Retrain all five new heads, tune and validate"
    )
    p.add_argument("--no-predict", action="store_true")
    p.add_argument("--compare", type=Path, help="Previous CT answer.csv")
    p.add_argument(
        "--reuse",
        type=Path,
        nargs=3,
        metavar=("GRAPH", "MATCHED", "CT_CACHE"),
        help="Optional verified graph snapshot, matched calibration and CT cache with raw/ and data/ or features/",
    )
    a = p.parse_args()
    valid = a.validate or a.train
    src = a.source.resolve()
    w = a.cache.resolve()
    out = a.out.resolve()
    if not __debug__ or a.threads < 1 or (a.no_predict and not valid):
        p.error("Check options and run Python without -O")
    if w in (src, HERE, HERE / "results") or out in (src, HERE, HERE / "results"):
        p.error("Use independent output and cache directories")
    w.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    for k, n in [
        ("OMP_NUM_THREADS", a.threads),
        ("POLARS_MAX_THREADS", 4),
        ("OPENBLAS_NUM_THREADS", 1),
        ("VECLIB_MAXIMUM_THREADS", 1),
    ]:
        os.environ.setdefault(k, str(n))
    os.environ.setdefault("MPLCONFIGDIR", str(w / "mpl"))
    cov = HERE / "ct/results"
    for n, h in read(cov / "sources.json").items():
        assert sha(src / n) == h, n
    flags = ["--threads", a.threads]
    hi = 7 if valid else 0
    lo = 1 if a.no_predict else 0
    if a.reuse:
        graph, matched, base = map(Path.resolve, a.reuse)
        feat = base / "features" if (base / "features").exists() else base / "data"
        for d in range(hi, lo - 1, -1):
            check_snapshot(graph, d, "sp")
            if d in (4, 5):
                check_snapshot(matched, d, "calibration")
    else:
        base = w / "base"
        graph = base / "graph"
        matched = base / "matched"
        feat = base / "features"
        py(
            "ct/run",
            src,
            "--cache",
            base,
            "--out",
            w / "baseline",
            *flags,
            *(["--validate"] if valid else []),
            *(["--no-predict"] if a.no_predict else []),
        )
    paths = w / "paths"
    private = w / "filters"
    paths.mkdir(exist_ok=True, parents=True)
    py("prepare_exclusions", src, private)
    cxx = [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-pthread"]
    call(*cxx, HERE / "paths.cpp", "-o", w / "search")
    extra = [base / "raw", feat, private, paths, a.threads]
    call(w / "search", *extra, hi, lo)
    models = w / "models" if a.train else HERE / "models"
    res = out if valid else HERE / "results"
    args = [
        "--cache",
        graph,
        "--matched",
        matched,
        "--data",
        feat,
        "--paths",
        paths,
        "--models",
        models,
        "--results",
        res,
        *flags,
    ]
    if valid:
        call(w / "search", *extra, 7, 1, "audit")
        py("audit_sessions", *args)
        call(*cxx, HERE / "outcomes.cpp", "-o", w / "outcomes")
        call(w / "outcomes", base / "raw", feat, paths, 7, 4)
        if a.train:
            py("session_models", "pilot", *args)
        py("scoring", "pilot", *args)
        py("select_session_weights", *args)
        if not a.train:
            assert (
                read(out / "policy.json")["selected"]["policy"]
                == read(HERE / "results/policy.json")["selected"]["policy"]
            )
        if a.train:
            py("session_models", "final", *args)
        call(w / "outcomes", base / "raw", feat, paths, 3, 1)
        py("scoring", "final", *args)
        py("validate_sessions", *args)
        py("session_intervals", "--results", out)
        py("check", "--results", out, "--metrics-only")
        if not read(out / "decision.json")["promote"]:
            raise SystemExit("No deployment, CSV left untouched")
    if not a.no_predict:
        py(
            "submit_sessions",
            src,
            "--out",
            out,
            *args,
            *(["--compare", a.compare.resolve()] if a.compare else []),
        )
        if not a.train:
            assert (
                sha(out / "answer.csv") == (HERE / "results/answer.sha256").read_text().split()[0]
            )


if __name__ == "__main__":
    main()
