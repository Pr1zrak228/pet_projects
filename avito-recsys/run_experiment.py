"""Run the offline Avito experiments while preserving the archived results."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from download_data import FILES


ROOT = Path(__file__).resolve().parent
STAGES = ("eda", "als", "item2vec", "hybrid", "ranker", "diversify")


def commands(data, cache, metrics):
    return {
        "eda": [
            ("personalized_baseline.py", "--data", data, "--output", metrics / "personalized_results.json"),
        ],
        "als": [
            ("compare_als.py", "--data", data, "--output", metrics / "als_results.json",
             "--predictions-dir", cache),
        ],
        "item2vec": [
            ("compare_item2vec.py", "--data", data, "--previous", metrics / "als_results.json",
             "--checkpoints", cache, "--output", metrics / "item2vec_results.json"),
        ],
        "hybrid": [
            ("hybrid_retrieval.py", "--data", data, "--predictions", cache,
             "--previous", metrics / "item2vec_results.json", "--output", metrics / "hybrid_retrieval_results.json"),
        ],
        "ranker": [
            ("ranker_features.py", "--data", data, "--workspace", cache,
             "--quota-report", metrics / "hybrid_retrieval_results.json"),
            ("compare_ranker.py", "--workspace", cache, "--previous", metrics / "hybrid_retrieval_results.json",
             "--output", metrics / "catboost_ranker_results.json"),
        ],
        "diversify": [
            ("diversify.py", "--workspace", cache, "--item-features", data / "item_features.parquet",
             "--ranker-results", metrics / "catboost_ranker_results.json",
             "--output", metrics / "diversification_results.json"),
        ],
    }


def check_data(data, run_dir):
    inputs = {}
    for name in FILES:
        path = data / name
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Run python download_data.py --data {data} first.")
        info = path.stat()
        inputs[name] = {"path": str(path), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns}
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = run_dir / "inputs.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != inputs:
        raise SystemExit("Input files changed. Use a fresh --run-dir to avoid mixing artifacts.")
    manifest.write_text(json.dumps(inputs, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all", choices=("all", *STAGES))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/local")
    args = parser.parse_args()
    data, run_dir = args.data.resolve(), args.run_dir.resolve()
    check_data(data, run_dir)
    cache, metrics = run_dir / "cache", run_dir / "metrics"
    cache.mkdir(exist_ok=True)
    metrics.mkdir(exist_ok=True)
    steps = commands(data, cache, metrics)
    for stage in STAGES if args.stage == "all" else (args.stage,):
        for script, *options in steps[stage]:
            command = [sys.executable, str(ROOT / "src" / script), *map(str, options)]
            print(shlex.join(command), flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
