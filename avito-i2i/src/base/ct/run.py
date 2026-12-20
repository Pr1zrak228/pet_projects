"""End-to-end entry point for this dataset. Raw input, frozen weights or a training replay."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from graph_snapshot import check_snapshot

HERE = Path(__file__).resolve().parent
CORE = HERE / "core"


def read(p):
    return json.loads(p.read_text())


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def call(*cmd, stdout=None):
    print("Running", *cmd, flush=True)
    t = time.monotonic()
    subprocess.run(list(map(str, cmd)), check=True, stdout=stdout)
    print("Elapsed", round(time.monotonic() - t, 2), flush=True)


def py(name, *cmd):
    call(sys.executable, "-u", HERE / name, *cmd)


def calibration(root, matched, threads):
    sys.path.insert(0, str(CORE))
    from focus_audit import audit
    from make_scores import collect

    src = root / "cache/partitions"
    engine = root / "cache/focus"
    fold = matched / "fold"
    data = matched / "data"
    data.mkdir(exist_ok=True, parents=True)
    shutil.copytree(CORE / "frozen/fold", fold, dirs_exist_ok=True)
    for k in ["model.cbm", "head.cbm"]:
        shutil.copyfile(HERE / "calibration" / k, fold / "early" / k)
    for d in (5, 4):
        with tempfile.TemporaryDirectory(dir=matched) as tmp:
            tmp = Path(tmp)
            raw = tmp / f"{d}.bin"
            with raw.open("wb") as f:
                call(engine, src, tmp, d, d, d, threads, stdout=f)
            audit(engine, src, raw, matched / f"audit{d}.json", threads)
            shutil.copyfile(tmp / "features.txt", data / "features.txt")
            with raw.open("rb") as f:
                collect(matched, d, threads, f, data / f"scores{d}.npz")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--cache", type=Path, default=Path("cache_transfer"))
    p.add_argument("--out", type=Path, default=Path("prediction"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument(
        "--scores-cache", type=Path, help="Optional exact graph snapshots from this experiment"
    )
    p.add_argument("--matched-cache", type=Path, help="Optional calibrated snapshots for the pilot")
    p.add_argument("--validate", action="store_true")
    p.add_argument("--train", action="store_true", help="Fit all new models and rerun validation")
    p.add_argument("--no-predict", action="store_true")
    p.add_argument(
        "--compare", type=Path, help="SP answer.csv for the optional full regression check"
    )
    a = p.parse_args()
    valid = a.validate or a.train
    if a.threads < 1 or (not valid and a.no_predict):
        p.error("Invalid run mode or thread count")
    src, work, out = [x.resolve() for x in (a.data, a.cache, a.out)]
    if out in (HERE, HERE / "results", src) or work in (HERE, HERE / "results", src):
        p.error("Choose separate output and cache directories")
    for folder in (out, work):
        folder.mkdir(exist_ok=True, parents=True)
    os.environ["PYTHONPATH"] = str(CORE) + os.pathsep + os.environ.get("PYTHONPATH", "")
    os.environ.setdefault("MPLCONFIGDIR", str(work / "mpl"))
    for var in [
        "OMP_NUM_THREADS",
        "POLARS_MAX_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ]:
        os.environ.setdefault(
            var, str(a.threads) if var in ["OMP_NUM_THREADS", "POLARS_MAX_THREADS"] else "1"
        )
    reports = HERE / "results"
    th = ["--threads", a.threads]
    if not __debug__:
        raise RuntimeError("Verification requires standard Python, without -O")
    for name, h in read(reports / "sources.json").items():
        if sha(src / name) != h:
            raise ValueError(f"{name} differs from the benchmark snapshot")
    root = work / "graph"
    matched = work / "matched"
    coreout = work / "sp_results"
    days = ([7, 6, 5, 4, 3, 2, 1] if valid else []) + ([] if a.no_predict else [0])
    if a.scores_cache:
        root = a.scores_cache.resolve()
        coreout = CORE / "reports"
        for d in days:
            check_snapshot(root, d, "sp")
        if valid:
            if not a.matched_cache:
                p.error("--matched-cache is required with --scores-cache for validation")
            matched = a.matched_cache.resolve()
            for d in [5, 4]:
                check_snapshot(matched, d, "calibration")
    else:
        py(
            "core/run.py",
            src,
            "--cache",
            root,
            "--out",
            coreout,
            *th,
            *(["--validate"] if valid else []),
            *(["--no-predict"] if a.no_predict else []),
        )
        if valid:
            calibration(root, matched, a.threads)
    raw = work / "raw"
    feat = work / "features"
    binary = work / "bridge"
    if not (raw / "done").exists():
        py("prepare_cross.py", src, raw)
    py("inputs.py", root, raw, feat, *days)
    call(
        os.environ.get("CXX", "c++"),
        "-std=c++17",
        "-O3",
        "-pthread",
        HERE / "bridge.cpp",
        "-o",
        binary,
    )
    call(binary, raw, feat, a.threads, max(days), min(days))
    models = work / "models" if a.train else HERE / "models"
    opts = ["--cache", root, "--matched", matched, "--data", feat, "--models", models, *th]
    if valid:
        call(binary, raw, feat, a.threads, 7, 1, "audit")
        py("audit_transfer.py", feat, root, coreout, out / "audit.json")
        opts += ["--results", out]
        if a.train:
            py("transfer.py", "train", "pilot", *opts)
        py("select_policy.py", *opts)
        if not a.train:
            new = read(out / "lock.json")
            old = read(reports / "lock.json")
            for key in ("selected", "margin", "weights", "selected_weights"):
                assert new[key] == old[key]
        if a.train:
            py("transfer.py", "train", "final", *opts)
        py("evaluate_transfer.py", *opts, "--reference", CORE / "reports/final_queries.npz")
        if not read(out / "decision.json")["promote"]:
            raise SystemExit("No upgrade, CSV left untouched")
        py("check_transfer.py", "--results", out, "--metrics-only")
    else:
        opts += ["--results", reports]
    if not a.no_predict:
        py(
            "submit_transfer.py",
            src,
            "--output",
            out,
            "--baseline-sha",
            CORE / "reports/answer.sha256",
            *opts,
            *(["--compare", a.compare.resolve()] if a.compare else []),
        )
        if not a.train:
            assert sha(out / "answer.csv") == (reports / "answer.sha256").read_text().split()[0]


if __name__ == "__main__":
    main()
