"""Optional batch retraining recipe for original scorers and retrieval.

Use the graph cache prepared by the inference pipeline. Fit the backbone in
a separate working directory so the packaged checkpoints stay intact.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("cache_rank"))
    p.add_argument("--out", type=Path, default=Path("refit_backbone"))
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    parts = args.cache.resolve() / "cache/partitions"
    assert (parts / "ready").exists()
    root = args.out.resolve()
    if root == HERE or root.exists():
        raise ValueError("Use a new output directory")
    work = root / "work"
    for sub in ("data", "early", "models", "head"):
        (work / sub).mkdir(exist_ok=True, parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(work / "mpl"))
    th = ["--threads", args.threads]

    def call(*cmd, file=None):
        print(*cmd, flush=True)
        if file:
            with file.open("wb") as f:
                subprocess.run(list(map(str, cmd)), check=True, stdout=f)
        else:
            subprocess.run(list(map(str, cmd)), check=True)

    def py(k, *args):
        call(sys.executable, "-u", HERE / (k + ".py"), *args)

    def install(src, rel):
        dest = root / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)

    def build(name, *flags):
        dst = work / name
        call(
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            "-pthread",
            *flags,
            HERE / "engine.cpp",
            "-o",
            dst,
        )
        return dst

    plain = build("base")
    nn = build("neural", "-DSEQUENCE")
    graph = build("graph", "-DSEQUENCE", "-DGRAPH")
    for name, earliest in [("frozen/early", 4), ("development", 3), ("", 2)]:
        # Only the Logloss classifier has an extra training day on the last snapshot.
        for mode in ["model", "head"]:
            if earliest == 2 and mode == "head":
                install(root / "development/head.cbm", "head.cbm")
                continue
            path = work / "early" / ("c.bin" if mode == "model" else "h.bin")
            call(
                plain,
                parts,
                work / "early",
                14,
                earliest,
                1,
                args.threads,
                *(["head"] if mode == "head" else []),
                file=path,
            )
            out = work / "early" / (mode + ".cbm")
            py("fit", work / "early", out, path, *th, *(["--head"] if mode == "head" else []))
            install(out, Path(name) / out.name)
            if mode == "model" and earliest == 4:
                py("graph_fit", work, "teacher", *th)
                install(work / "teacher.cbm", "frozen/teacher.cbm")
            path.unlink()
        if earliest >= 3:
            file = work / "early/seq.bin"
            call(nn, parts, work / "early", 11, earliest, 2, args.threads, file=file)
            py("learn", work / "early", file, *th, "--models", "item2vec")
            install(
                work / "early/item2vec.pt",
                ("frozen/early/" if earliest == 4 else "networks/") + "item2vec.pt",
            )
            file.unlink()
    for day in range(10, 3, -1):
        file = work / f"data/{day}.bin"
        call(graph, parts, work / "data", day, day, 3, args.threads, file=file)
        py("graph_fit", work, "sample", "--day", day, *th)
        file.unlink()
    py("graph_fit", work, "fit", "--code", "RGHL", *th)
    install(work / "models/RGHL.txt", "frozen/models/RGHL.txt")
    py("export_miner", work / "miner.hpp", "--teacher", work / "teacher.cbm")
    miner = build("miner", "-DMINE", "-DFOCUS", "-I", work)
    call(miner, parts, work / "data", 10, 4, 3, args.threads, file=work / "data/mine.bin")
    py("focus_fit", work, *th, "--teacher", work / "teacher.cbm")
    install(work / "head/errors.cbm", "frozen/head/errors.cbm")
    install(work / "head/training.json", "frozen/head/training.json")


if __name__ == "__main__":
    main()
