"""Recompute the validation cohort with every real post-cutoff event removed."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from blockio import HIST, TAIL, L, batches


def signatures(stream, day):
    result = {}
    for meta, hist, rows in batches(stream, 61):
        start = 0
        for t, (d, gid, row, uid, anchor, total, known, n) in enumerate(meta):
            assert d == day and uid == row
            a = rows[start : start + n].copy()
            # Relevance is the only field allowed to differ in each item row.
            a[:, 1] = 0
            key = (gid, uid)
            assert key not in result
            result[key] = (anchor, n, hashlib.sha256(hist[t].tobytes() + a.tobytes()).digest())
            start += n
    return result


def truncate_market(source, dest, users, dummy, cut):
    raw = np.fromfile(source, dtype="i4").reshape(-1, 6)
    history = raw[raw[:, 2] < cut]
    del raw
    history[history[:, 2] + history[:, 5] >= cut, 5] = 9_000_000
    assert not np.any(history[:, 1] == dummy)
    # To keep the same cohort in the evaluator, add a single dummy contact
    # at the boundary for each fixed query. The dummy has no prefix features.
    ends = np.flatnonzero(np.r_[history[:-1, 0] != history[1:, 0], True])
    selected = ends[np.isin(history[ends, 0], np.array(users, dtype="i4"))]
    assert len(selected) == len(users)
    insert = selected + 1 + np.arange(len(selected))
    out = np.empty((len(history) + len(selected), 6), dtype="i4")
    mask = np.ones(len(out), dtype=bool)
    mask[insert] = False
    out[mask] = history
    out[insert] = [0, dummy, cut, 0, 2, 9_000_000]
    out[insert, 0] = history[selected, 0]
    out.tofile(dest)


def audit(engine, cache, validation, report, threads):
    day = int(validation.stem)
    cut = -86400 * day
    names = (validation.parent / "features.txt").read_text().split()
    with validation.open("rb") as stream:
        before = signatures(stream, day)
    assert before
    groups = {}
    for gid, uid in before:
        groups.setdefault(gid, []).append(uid)
    with tempfile.TemporaryDirectory(dir=validation.parent) as tmp:
        root = Path(tmp)
        shutil.copyfile(cache / "markets.tsv", root / "markets.tsv")
        messages = np.fromfile(cache / "messages.bin", dtype="i4").reshape(-1, 3)
        messages = messages[messages[:, 2] < cut]
        dummy = -2147483648
        assert not np.any(messages[:, 1] == dummy)
        messages.tofile(root / "messages.bin")
        for gid, uids in groups.items():
            name = f"e{gid}.bin"
            truncate_market(cache / name, root / name, uids, dummy, cut)
        (root / "ready").touch()
        with subprocess.Popen(
            [str(engine.resolve()), tmp, tmp, str(day), str(day), str(day), str(threads)],
            stdout=subprocess.PIPE,
        ) as proc:
            after = signatures(proc.stdout, day)
            assert proc.wait() == 0
        assert names == (root / "features.txt").read_text().split()
        assert before.keys() == after.keys()
        different = sum(before[key] != after[key] for key in before)
        assert different == 0, f"Feature differences in {different} queries"
        result = dict(
            cutoff_seconds=cut,
            queries=len(before),
            markets=len(groups),
            base_features=len(names),
            graph_fields=13,
            reranking_fields=48,
            pair_features=TAIL,
            history_shape=[L, HIST],
            candidate_rows=sum(v[1] for v in before.values()),
            changed_queries=different,
        )
        print(result)
        report.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["engine", "cache", "validation", "report"]:
        p.add_argument(key, type=Path)
    p.add_argument("--threads", type=int, default=3)
    args = p.parse_args()
    audit(args.engine, args.cache, args.validation, args.report, args.threads)
