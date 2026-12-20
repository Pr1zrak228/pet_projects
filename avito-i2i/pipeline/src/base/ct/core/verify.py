"""Independent checks using original parquet inputs, not cached training arrays."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "4")
import polars as pl
from polars import col as c


def verify(data, dest, extra):
    name = "answer_extra" if extra else "answer"
    path = dest / (name + ".csv")
    if not extra:
        assert path.stat().st_size <= 5_000_000
    requests = pl.read_parquet(data / ("requests_extra.parquet" if extra else "requests.parquet"))
    csv = pl.read_csv(
        path,
        missing_utf8_is_empty_string=True,
        schema={"request_id": pl.String, "item_ids": pl.String},
    )
    with path.open("r", encoding="utf-8") as stream:
        assert stream.readline().strip() == "request_id,item_ids"
    assert csv["request_id"].equals(requests["request_id"]) and csv["request_id"].n_unique() == len(
        requests
    )
    if extra:
        main = pl.read_csv(dest / "answer.csv", missing_utf8_is_empty_string=True)
        assert main.join(csv, on=["request_id", "item_ids"], how="anti").height == 0
    assert csv["item_ids"].str.contains(r"^(-?[0-9]+( -?[0-9]+){0,9})?$").all()
    q = requests.with_columns(csv["item_ids"]).with_columns(
        pl.when(c("item_ids") == "")
        .then(pl.lit([], dtype=pl.List(pl.Int32)))
        .otherwise(
            c("item_ids").str.split(" ").list.eval(pl.element().cast(pl.Int32, strict=False))
        )
        .alias("ids")
    )
    assert q.select((c("ids").list.len() == c("ids").list.n_unique()).all()).item()
    q = q.with_columns(c("ids").list.len().alias("n"))
    g = ["microcat_id", "region_id"]
    cat = pl.scan_parquet(data / "catalog.parquet")
    msgs = (
        pl.scan_parquet(data / "history.parquet")
        .filter((c("event_type") == "first_text_message") & (c("event_time_offset_us") < 0))
        .select("user_id", "item_id")
        .unique()
        .collect(engine="streaming")
    )
    relevant = (
        pl.concat(
            [
                q.select(c("anchor_item_id").alias("item_id")),
                q.select("ids").explode("ids").rename({"ids": "item_id"}),
            ]
        )
        .drop_nulls()
        .unique()
    )
    meta = (
        cat.select("item_id", *g)
        .join(relevant.lazy(), on="item_id", how="semi")
        .collect(engine="streaming")
    )
    assert meta.height == len(relevant) and meta.n_unique("item_id") == len(meta)
    assert meta["region_id"].null_count() == 0
    q = q.join(meta, left_on="anchor_item_id", right_on="item_id", how="left")
    pairs = (
        q.filter(c("n") > 0)
        .select("user_id", "anchor_item_id", *g, "ids")
        .explode("ids")
        .rename({"ids": "item_id"})
    )
    assert len(pairs) == q["n"].sum() and pairs["item_id"].null_count() == 0
    assert not (pairs["item_id"] == pairs["anchor_item_id"]).any()
    assert pairs.join(meta, on=["item_id", *g], how="anti").height == 0
    assert pairs.join(msgs, on=["user_id", "item_id"], how="semi").height == 0
    short = q.filter(c("n") < 10)
    if len(short):
        possible = (
            cat.select("item_id", *g)
            .join(short.lazy().select("request_id", "user_id", "anchor_item_id", *g), on=g)
            .filter(c("item_id") != c("anchor_item_id"))
            .join(msgs.lazy(), on=["user_id", "item_id"], how="anti")
            .collect(engine="streaming")
        )
        assert len(possible) == short["n"].sum()
    summary = dict(
        file=path.name,
        bytes=path.stat().st_size,
        queries=len(csv),
        items=len(pairs),
        lengths={str(k): n for k, n in q.group_by("n").len().sort("n").iter_rows()},
        short_requests=short.select("request_id", "n").sort("request_id").to_dicts(),
        invalid_items=0,
        prior_messages=0,
        duplicates=0,
        anchors=0,
    )
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = [verify(args.data, args.dest, False)]
    if args.extra:
        result.append(verify(args.data, args.dest, True))
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
