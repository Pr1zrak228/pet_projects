"""Export active item metadata for day zero only."""

import sys
from pathlib import Path

import polars as pl


def main():
    src, out = map(Path, sys.argv[1:])
    cols = ["microcat_id", "region_id", "item_id", "location_id"]
    items = (
        pl.read_parquet(src / "catalog.parquet", columns=cols)
        .drop_nulls(cols[:3])
        .fill_null(-1)
        .sort(cols[:3])
    )
    items.to_numpy(order="c").astype("<i4").tofile(out / "catalog.bin")
    print("active rows", len(items))


if __name__ == "__main__":
    main()
