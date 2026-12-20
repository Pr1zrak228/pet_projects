"""Only global exclusions at time T and the catalogue at test time."""

import sys
from pathlib import Path

import polars as pl


def main():
    src, cache = map(Path, sys.argv[1:])
    cache.mkdir(exist_ok=True, parents=True)
    h = pl.scan_parquet(src / "history.parquet")
    m = (
        h.filter(pl.col("event_type") == "first_text_message")
        .select("user_id", "item_id", "event_time_offset_us")
        .collect(engine="streaming")
        .group_by("user_id", "item_id")
        .agg(pl.col("event_time_offset_us").min())
        .sort("event_time_offset_us", "user_id", "item_id")
    )
    for d in range(7, -1, -1):
        rows = m.filter(pl.col("event_time_offset_us") < (-d * 86400000000)).select(
            "user_id", "item_id"
        )
        rows.to_numpy(order="c").astype("<i4").tofile(cache / f"contact{d}.bin")
        print("prior contacts", d, len(rows))
    cat = pl.read_parquet(
        src / "catalog.parquet", columns=["microcat_id", "region_id", "item_id"]
    ).drop_nulls()
    cat.sort("microcat_id", "region_id", "item_id").to_numpy(order="c").astype("<i4").tofile(
        cache / "live0.bin"
    )
    print("catalog", len(cat))


if __name__ == "__main__":
    main()
