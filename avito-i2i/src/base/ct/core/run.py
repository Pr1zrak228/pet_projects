"""Reproduce inference, evaluate the frozen arms, or train OOF corrections."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from time import monotonic

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--cache", type=Path, default=Path("cache_rank"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--validate", action="store_true", help="Replay all seven days and rerun cutoff checks"
    )
    p.add_argument(
        "--train", action="store_true", help="Fit R, L, A on chronological predictions and validate"
    )
    p.add_argument(
        "--refit-fold",
        action="store_true",
        help="Also retrain the earlier snapshot for out-of-time scoring",
    )
    p.add_argument("--no-predict", action="store_true")
    p.add_argument(
        "--compare", type=Path, help="Previous graph-only answer.csv for regression testing"
    )
    a = p.parse_args()
    if a.threads < 1:
        p.error("threads must be positive")
    train = a.train or a.refit_fold
    validate = a.validate or train
    src = a.data.resolve()
    root = a.cache.resolve()
    dest = a.out.resolve()
    if dest == HERE or root == HERE:
        p.error("Use separate output and cache directories")
    cache = root / "cache"
    parts = cache / "partitions"
    data = root / "data"
    fold = root / "fold"
    for directory in [dest, cache, data, root / "head", root / "models", root / "early"]:
        directory.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "mpl"))
    for var in ["OMP_NUM_THREADS", "POLARS_MAX_THREADS", "VECLIB_MAXIMUM_THREADS"]:
        os.environ.setdefault(var, str(a.threads))

    def call(*cmd, file=None):
        start = monotonic()
        print("Running", " ".join(map(str, cmd)), flush=True)
        if file:
            with file.open("wb") as f:
                subprocess.run(list(map(str, cmd)), stdout=f, check=True)
        else:
            subprocess.run(list(map(str, cmd)), check=True)
        print("Elapsed", round(monotonic() - start, 2), "s", flush=True)

    def py(name, *args):
        call(sys.executable, "-u", HERE / (name + ".py"), *args)

    files = ["history.parquet", "catalog.parquet", "requests.parquet"]
    manifest = dict(
        source=str(src),
        script=hashlib.sha256((HERE / "prepare.py").read_bytes()).hexdigest(),
        files={n: [(src / n).stat().st_size, (src / n).stat().st_mtime_ns] for n in files},
    )
    if (parts / "ready").exists():
        if json.loads((parts / "manifest.json").read_text()) != manifest:
            raise ValueError("Input changed, use a fresh cache")
    else:
        py("prepare", src, parts)
        (parts / "manifest.json").write_text(json.dumps(manifest))
    cxx = [os.environ.get("CXX", "c++"), "-std=c++17", "-pthread", "-O3"]
    engine = cache / "focus"
    call(*cxx, "-DSEQUENCE", "-DGRAPH", "-DFOCUS", HERE / "engine.cpp", "-o", engine)
    th = ["--threads", a.threads]
    for file in [
        "early/model.cbm",
        "early/head.cbm",
        "early/item2vec.pt",
        "models/RGHL.txt",
        "head/errors.cbm",
    ]:
        shutil.copyfile(HERE / "frozen" / file, root / file)
    if a.refit_fold:
        for k in ("early", "data", "head", "models"):
            (fold / k).mkdir(exist_ok=True, parents=True)
        shutil.copyfile(HERE / "frozen/teacher.cbm", fold / "teacher.cbm")
        graph = cache / "graph"
        call(*cxx, "-DSEQUENCE", "-DGRAPH", HERE / "engine.cpp", "-o", graph)
        for d in (10, 9, 8):
            file = fold / f"data/{d}.bin"
            call(graph, parts, fold / "data", d, d, 3, a.threads, file=file)
            py("fold", fold, "--day", d, *th)
            file.unlink()
        py("fold", fold, *th)
        py("export_miner", cache / "miner.hpp")
        call(*cxx, "-DFOCUS", "-DMINE", "-I", cache, HERE / "engine.cpp", "-o", cache / "miner")
        call(
            cache / "miner", parts, fold / "data", 10, 8, 3, a.threads, file=fold / "data/mine.bin"
        )
        py("focus_fit", fold, *th)
    elif validate:
        shutil.copytree(HERE / "frozen/fold", fold, dirs_exist_ok=True)
    if not train:
        for model in ["pilot", "final"]:
            shutil.copytree(HERE / "frozen" / model, root / model, dirs_exist_ok=True)
    decision = HERE / "reports/decision.json"
    if validate:
        for d in [7, 6, 5, 4, 3, 2, 1]:
            # Avoid retaining tens of gigabytes of transient binary candidate blocks.
            with tempfile.TemporaryDirectory(dir=root) as temp:
                tmp = Path(temp)
                file = tmp / f"{d}.bin"
                call(engine, parts, tmp, d, d, d, a.threads, file=file)
                py("focus_audit", engine, parts, file, dest / f"audit{d}.json", *th)
                shutil.copyfile(tmp / "features.txt", data / "features.txt")
                from make_scores import collect

                with file.open("rb") as f:
                    collect(root, d, a.threads, f, data / f"scores{d}.npz")
            if d == 6 and train:
                py("corrections", root, "pilot", *th)
            if d == 4:
                py("rank_eval", root, dest, "pilot", *th)
                if train:
                    py("corrections", root, "final", *th)
        py("rank_eval", root, dest, "final", *th)
        py("rank_eval", root, dest, "confirm")
        decision = dest / "decision.json"
        if not json.loads(decision.read_text())["promote"]:
            raise SystemExit("Per-day validation failed, CSV left untouched")
    if not a.no_predict:
        py("make_scores", root, 0, *th)
        opts = ["--compare", a.compare.resolve()] if a.compare else []
        py("submit", root, dest, decision, *th, *opts)
        py("verify", src, dest, "--report", dest / "checks.json")


if __name__ == "__main__":
    main()
