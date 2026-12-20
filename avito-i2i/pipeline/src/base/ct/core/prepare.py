"""Convert parquet into compact, per-market binary arrays with bounded RAM."""

import argparse
import os
from pathlib import Path
from time import monotonic

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import numpy as np
import polars as pl

G = ["microcat_id", "region_id"]
EV = ["user_id", "item_id", "t", "location_id", "kind", "gap"]
CHUNK = 1_500_000
PARTS = 32


def write_parts(frame, key, cols, root, prefix):
    frame = frame.sort(key, maintain_order=True)
    arr = frame.select(cols).to_numpy(order="c")
    assert arr.dtype == np.int32
    keys, starts = np.unique(frame[key].to_numpy(), return_index=True)
    for j, key_id in enumerate(keys):
        end = starts[j + 1] if j + 1 < len(keys) else len(arr)
        with (root / f"{prefix}{key_id}.bin").open("ab") as f:
            arr[starts[j] : end].tofile(f)


def prepare(data, root, extra):
    # A fresh cache keeps partially written event blocks out of later runs.
    start = monotonic()

    def log(*a):
        print(f"[{monotonic() - start:.1f}s]", *a, flush=True)

    root.mkdir(parents=True, exist_ok=True)
    if any(root.glob("*.bin")):
        raise ValueError("Use an empty cache directory for preparation")

    def scan(name):
        return pl.scan_parquet(data / (name + ".parquet"))

    q = scan("requests_extra" if extra else "requests").collect()
    assert q.n_unique("request_id") == len(q)
    q.write_csv(root / "requests.csv")
    q = q.with_row_index("row").cast({"row": pl.Int32}).rename({"anchor_item_id": "item_id"})
    cat = scan("catalog")
    h = scan("history")
    # A dictionary assigns storage partitions only. Neither sizes nor future
    # availability of catalog items are used by historical feature generation.
    groups = (
        pl.concat([x.select(G).drop_nulls().unique().collect(engine="streaming") for x in (h, cat)])
        .unique()
        .sort(G)
    )
    groups = groups.with_row_index("gid").cast({"gid": pl.Int32})
    groups.write_csv(root / "markets.tsv", separator="\t", include_header=False)
    anchors = []
    for part in cat.collect_batches(chunk_size=CHUNK):
        part = part.join(groups, on=G, how="inner")
        anchors.append(q.join(part, on="item_id", how="inner"))
        write_parts(part, "gid", ["item_id", "location_id"], root, "c")
    anchors = pl.concat(anchors)
    assert len(anchors) == len(q) and anchors.n_unique("row") == len(q)
    anchors = anchors.with_columns(
        (pl.col("anchor_view_offset_us") // 1_000_000).cast(pl.Int32).alias("t")
    )
    write_parts(anchors, "gid", ["row", "user_id", "item_id", "t"], root, "q")
    log(len(q), "queries,", len(groups), "partitions")
    types = {"view": 0, "favorite": 1, "first_text_message": 2}
    h = h.select(
        "user_id",
        "item_id",
        "location_id",
        *G,
        pl.col("event_type").replace_strict(types, return_dtype=pl.Int32).alias("kind"),
        (pl.col("event_time_offset_us") // 1_000_000).cast(pl.Int32).alias("t"),
        (pl.col("user_id") % PARTS).alias("bucket"),
    )
    n = 0
    # Partition by buyer first. This permits measuring the next event even
    # when it belongs to a different market. Censor gaps at each cutoff in C++.
    with (root / "messages.bin").open("wb") as f:
        for part in h.collect_batches(chunk_size=CHUNK):
            assert part["t"].max() < 0
            part.filter(pl.col("kind") == 2).select("user_id", "item_id", "t").to_numpy(
                order="c"
            ).tofile(f)
            part = part.join(groups, on=G, how="left").with_columns(pl.col("gid").fill_null(-1))
            write_parts(part, "bucket", EV[:5] + ["gid"], root, "bucket")
            n += len(part)
    log(n, "events")
    for b in range(PARTS):
        path = root / f"bucket{b}.bin"
        a = np.fromfile(path, dtype="i4").reshape((-1, 6))
        part = pl.DataFrame(a, schema=EV[:5] + ["gid"], orient="row").sort(
            "user_id", "t", "kind", "item_id"
        )
        gap = (
            pl.when(pl.col("user_id").shift(-1) == pl.col("user_id"))
            .then(pl.col("t").shift(-1) - pl.col("t"))
            .otherwise(9_000_000)
        )
        part = part.with_columns(gap.alias("gap")).filter(pl.col("gid") >= 0)
        write_parts(part, "gid", EV, root, "e")
        path.unlink()
        if b % 8 == 7:
            log(b + 1, "of", PARTS, "buckets")
    (root / "ready").touch()
    log("done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "--extra", action="store_true", help="Prepare all requests_extra, including the main test"
    )
    args = p.parse_args()
    prepare(args.data, args.cache, args.extra)
