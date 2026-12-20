"""Compare input hashes before and after removing all events at or past each cutoff."""

import hashlib

from pipeline_config import ROOT, log, options, read, sha, write

from graph_snapshot import check_snapshot


def run(a):
    records = {}
    for d in range(7, 0, -1):
        left = a.features / f"snapshot{d}"
        right = a.features / f"verify{d}"
        files = sorted([p.name for p in left.glob("*.bin") if not p.name.startswith("goals")])
        assert len(files) > 0 and set(files) == set(p.name for p in right.glob("*.bin"))
        digest = hashlib.sha256()
        for name in files:
            value = sha(left / name)
            assert value == sha(right / name)
            digest.update((name + value).encode())
        old = read(ROOT / "base/results/audit.json")[str(d)]
        assert old["same"] and old["before"] == old["after"] == sha(a.paths / f"path{d}.bin")
        check_snapshot(a.cache, d, "sp")
        if d in (5, 4):
            check_snapshot(a.matched, d, "calibration")
        assert (
            sha(a.data / f"features{d}.bin")
            == read(ROOT / "base/ct/results/audit.json")[str(d)]["before"]
        )
        records[str(d)] = dict(
            same=True,
            inputs=len(files),
            queries=old["queries"],
            cutoff=-d * 86400,
            digest=digest.hexdigest(),
        )
        log(d, records[str(d)])
    write(a.results / "audit.json", records)


if __name__ == "__main__":
    run(options().parse_args())
