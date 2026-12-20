"""Generate answer.csv from the three public Parquet files or replay temporal validation."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from src.base.ct.graph_snapshot import check_snapshot
from src.pipeline_config import ROOT, log, read, sha


def run(*cmd):
    log("Running", *cmd)
    t = time.monotonic()
    subprocess.run(list(map(str, cmd)), check=True)
    log("seconds", round(time.monotonic() - t, 2))


def py(name, *args):
    run(sys.executable, "-u", (ROOT.parent if name == "check" else ROOT) / (name + ".py"), *args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "data", type=Path, help="Folder containing history, catalog and requests in Parquet format"
    )
    p.add_argument("--cache", type=Path, default=Path("cache"))
    p.add_argument("--out", type=Path, default=Path("prediction"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--train", action="store_true", help="Fit all new snapshots and verify on three dates"
    )
    p.add_argument(
        "--validate", action="store_true", help="Replay seven historical cutoffs with frozen models"
    )
    p.add_argument(
        "--no-predict",
        action="store_true",
        help="Stop after evaluation (requires --validate or --train)",
    )
    p.add_argument("--compare", type=Path, help="Previous RDMA CSV for comparison")
    p.add_argument(
        "--reuse",
        type=Path,
        nargs=4,
        metavar=("GRAPH", "MATCHED", "CT", "PATHS"),
        help="Optional existing graph, calibrated, CT and sequence caches",
    )
    a = p.parse_args()
    valid = a.train or a.validate
    src, root, out = [x.resolve() for x in (a.data, a.cache, a.out)]
    if not __debug__ or a.threads < 1 or (a.no_predict and not valid):
        p.error("Check parameters and use Python without -O")
    protected = (ROOT, ROOT.parent, src, ROOT.parent / "results", ROOT.parent / "models")
    if out in protected or root in protected or out == root:
        p.error("Use separate output/cache directories")
    for n, h in read(ROOT / "base/ct/results/sources.json").items():
        if not (src / n).is_file():
            p.error(f"Missing input file {src / n}")
        if sha(src / n) != h:
            p.error(f"{n} differs from the data used for this submission")
    for k, v in [
        ("POLARS_MAX_THREADS", 4),
        ("OMP_NUM_THREADS", a.threads),
        ("VECLIB_MAXIMUM_THREADS", 1),
        ("OPENBLAS_NUM_THREADS", 1),
        ("MPLCONFIGDIR", root / "mpl"),
    ]:
        os.environ.setdefault(k, str(v))
    x = root / "features"
    x.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    threads = ["--threads", a.threads]
    hi = 7 if valid else 0
    lo = 1 if a.no_predict else 0
    # Upstream models emit graph scores and session sequences, keyed by request.
    # Every subsequent stage consumes these files, never a previous CSV.
    if a.reuse:
        graph, matched, ct, paths = [v.resolve() for v in a.reuse]
        data = ct / "features" if (ct / "features").is_dir() else ct / "data"
        filters = root / "filters"
        py("base/prepare_exclusions", src, filters)
        if lo == 0:
            check_snapshot(graph, 0)
    else:
        prev = root / "previous"
        py(
            "base/run",
            src,
            "--cache",
            prev,
            "--out",
            root / "baseline",
            *threads,
            *(["--validate"] if valid else []),
            *(["--no-predict"] if a.no_predict else []),
        )
        ct = prev / "base"
        graph = ct / "graph"
        matched = ct / "matched"
        data = ct / "features"
        paths = prev / "paths"
        filters = prev / "filters"
    # Historical availability is estimated from the event prefix. The live catalog
    # must only enter the day-zero branch.
    if lo == 0:
        py("prepare_catalog", src, x)
    exe = root / "market"
    run(
        os.environ.get("CXX", "c++"),
        "-std=c++17",
        "-O3",
        "-pthread",
        ROOT / "market.cpp",
        "-o",
        exe,
    )
    market = [exe, ct / "raw", data, x, x, a.threads]
    run(*market, hi, lo, "build")
    md = root / "models" if a.train else ROOT.parent / "models"
    md.mkdir(exist_ok=True, parents=True)
    res = out if valid else ROOT.parent / "results"
    args = [
        "--cache",
        graph,
        "--matched",
        matched,
        "--data",
        data,
        "--paths",
        paths,
        "--features",
        x,
        "--models",
        md,
        *threads,
    ]
    common = [*args, "--results", res]
    cat = ["--filters", filters]
    if valid:
        run(*market, 7, 1, "audit")
        py("audit_cutoffs", *common)
        run(*market, 7, 4, "targets")
        py("early_fold", *common, *(["--train"] if a.train else []))
        if a.train:
            py("market_index", *cat, *common)
            py("catalog_retrieval", "fit", *cat, *common)
        py("catalog_retrieval", "early", *cat, *common)
        py("build_candidates", "base", 6, 5, 4, *common)
        py("build_candidates", "labels", 6, 5, 4, *cat, *common)
        if a.train:
            py("train_rankers", *common)
            py("repeat_explore", *common)
        py("rank_candidates", 5, 4, *common)
        # Select the weights before creating any of the three holdout label files.
        py("select_weights", *common)
        if not a.train:
            assert (
                read(res / "lock.json")["choice"]["weights"]
                == read(ROOT.parent / "results/lock.json")["choice"]["weights"]
            )
        py("catalog_retrieval", "main", *cat, *common)
        py("build_candidates", "base", 3, 2, 1, *common)
        py("rank_candidates", 3, 2, 1, *common)
        run(*market, 3, 1, "targets")
        py("build_candidates", "labels", 3, 2, 1, *cat, *common)
        py("evaluate", *common)
        py("check", "--metrics-only", "--results", res)
        if not read(res / "decision.json")["promote"]:
            raise SystemExit("Validation failed. No CSV written.")
    if not a.no_predict:
        py("catalog_retrieval", "test", *cat, *args, "--results", out)
        py("build_candidates", "base", 0, *common)
        py("rank_candidates", 0, *common)
        py(
            "submission",
            src,
            *common,
            "--out",
            out,
            *(["--compare", a.compare.resolve()] if a.compare else []),
        )
        digest = sha(out / "answer.csv")
        if not a.train:
            expected = (ROOT.parent / "results/answer.sha256").read_text().split()[0]
            if digest != expected:
                raise RuntimeError(f"CSV checksum mismatch. Expected {expected}, got {digest}")
        log("Generated", out / "answer.csv", "SHA-256", digest)


if __name__ == "__main__":
    main()
