"""Sort market-independent event histories by category, user and time."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import polars as pl


def prepare(data, out):
    start = monotonic()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.glob("events*.dat")):
        raise FileExistsError("Use an empty history cache")
    g = ["microcat_id", "region_id"]
    h = pl.scan_parquet(data / "history.parquet")
    c = pl.scan_parquet(data / "catalog.parquet")
    # Same storage dictionary as the local engine. Keys have no model meaning.
    groups = (
        pl.concat([s.select(g).drop_nulls().unique().collect(engine="streaming") for s in (h, c)])
        .unique()
        .sort(g)
    )
    groups = groups.with_row_index("gid").cast({"gid": pl.Int32})
    groups.write_csv(out / "markets.tsv", separator="\t", include_header=False)
    b = h.select(
        "user_id",
        "item_id",
        *g,
        "location_id",
        (pl.col("event_time_offset_us") // 1_000_000).cast(pl.Int32).alias("t"),
        pl.col("event_type")
        .replace_strict({"view": 0, "favorite": 1, "first_text_message": 2}, return_dtype=pl.Int32)
        .alias("kind"),
    )
    total = 0
    for f in b.collect_batches(chunk_size=1_500_000):
        f = f.join(groups, on=g, how="inner").sort("microcat_id")
        cats = f["microcat_id"].to_numpy()
        arr = f.select("user_id", "item_id", "t", "region_id", "location_id", "kind").to_numpy(
            order="c"
        )
        assert arr.dtype == np.int32 and np.all(arr[:, 2] < 0)
        labels, st = np.unique(cats, return_index=True)
        for j, cat in enumerate(labels):
            with (out / f"events{cat}.dat").open("ab") as fh:
                arr[st[j] : (st[j + 1] if j + 1 < len(st) else len(arr))].tofile(fh)
        total += len(arr)
    print(total, "classified events", round(monotonic() - start, 2), flush=True)
    ncat = 0
    for file in sorted(out.glob("events*.dat"), key=lambda f: -f.stat().st_size):
        a = np.fromfile(file, dtype="i4").reshape(-1, 6)
        table = pl.DataFrame(a, schema=["u", "i", "t", "r", "l", "k"], orient="row").sort(
            "u", "t", "k", "i", "r", "l"
        )
        table.to_numpy(order="c").tofile(file)
        ncat += 1
        del table, a
    print(ncat, "categories", round(monotonic() - start, 2), flush=True)
    (out / "done").write_text(json.dumps(dict(rows=total, categories=ncat)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    prepare(a.data, a.out)
