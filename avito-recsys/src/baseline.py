"""Compute a local popularity Recall@K on the AvitoTech clickstream."""

import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path

import duckdb


QUERY = """
WITH popular AS (
    SELECT item_id
    FROM read_parquet(?)
    WHERE "timestamp" >= ? AND "timestamp" < ?
    GROUP BY item_id
    ORDER BY COUNT(DISTINCT user_id) DESC, item_id
    LIMIT ?
), targets AS (
    SELECT DISTINCT user_id, item_id
    FROM read_parquet(?)
    WHERE "timestamp" >= ? AND "timestamp" < ?
      AND eid IN (SELECT mapped_eid FROM read_csv(?, header = true))
), per_user AS (
    SELECT targets.user_id, COUNT(*) AS target_count,
           COUNT(popular.item_id) AS hit_count
    FROM targets
    LEFT JOIN popular USING (item_id)
    GROUP BY targets.user_id
)
SELECT COUNT(*) AS users_with_targets,
       COALESCE(SUM(target_count), 0) AS unique_target_pairs,
       COALESCE(SUM(hit_count), 0) AS hits,
       AVG(CAST(hit_count AS DOUBLE) / target_count) AS recall,
       (SELECT COUNT(*) FROM popular) AS candidate_count
FROM per_user
"""


def avito_timestamp(day: date) -> int:
    # Avito stores Moscow wall-clock time as if the clock were set to UTC.
    return int(datetime.combine(day, time.min, timezone.utc).timestamp() * 1000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path, help="Path to eval_user_events.pq")
    parser.add_argument("contact_eids", type=Path, help="Path to contact_eids.csv")
    parser.add_argument("--cutoff", type=date.fromisoformat, default=date(2026, 4, 8))
    parser.add_argument("--k", type=int, default=200)
    args = parser.parse_args()
    if args.k < 1:
        parser.error("--k must be positive")
    for path in (args.events, args.contact_eids):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    popularity_start = args.cutoff - timedelta(days=14)
    holdout_end = args.cutoff + timedelta(days=7)
    with duckdb.connect() as connection:
        cursor = connection.execute(
            QUERY,
            [
                str(args.events),
                avito_timestamp(popularity_start),
                avito_timestamp(args.cutoff),
                args.k,
                str(args.events),
                avito_timestamp(args.cutoff),
                avito_timestamp(holdout_end),
                str(args.contact_eids),
            ],
        )
        metrics = dict(zip((column[0] for column in cursor.description), cursor.fetchone()))

    if not metrics["users_with_targets"]:
        parser.exit(1, "No contact targets in the holdout window. Check the input dates.\n")
    if not metrics["candidate_count"]:
        parser.exit(1, "No candidates in the popularity window. Check the input dates.\n")

    metrics[f"recall@{args.k}"] = metrics.pop("recall")
    metrics["popularity_start"] = popularity_start.isoformat()
    metrics["cutoff"] = args.cutoff.isoformat()
    metrics["holdout_end_exclusive"] = holdout_end.isoformat()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
