"""Plan overlapping NYC 311 update windows from a durable SQLite watermark.

This planner performs NO collection and NO checkpoint updates. A bounded replay
reduces missed-update risk; it does not guarantee CDC under mutable pagination.
"""
import argparse
import json
import sqlite3
from contextlib import closing
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from collect_nyc311_updates import timestamp


def _utc(value):
    return timestamp(value).astimezone(timezone.utc)


def _format(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def plan(database, *, end, overlap_hours=48, max_window_hours=168):
    if not isinstance(overlap_hours, int) or not 1 <= overlap_hours <= 168:
        raise ValueError("overlap-hours must be between 1 and 168")
    if not isinstance(max_window_hours, int) or not 1 <= max_window_hours <= 168:
        raise ValueError("max-window-hours must be between 1 and 168")
    db = Path(database)
    if not db.is_file():
        raise FileNotFoundError("Checkpoint database unavailable; bootstrap must be explicit")
    with closing(sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)) as con:
        row = con.execute(
            "SELECT end_exclusive FROM update_checkpoint WHERE stream='nyc311_updates'"
        ).fetchone()
    if row is None:
        raise ValueError("No checkpoint exists; bootstrap an initial completed window explicitly")
    watermark = _utc(row[0])
    upper = _utc(end)
    if upper <= watermark:
        raise ValueError("Requested end must be later than checkpoint")
    lower = watermark - timedelta(hours=overlap_hours)
    if upper - lower > timedelta(hours=max_window_hours):
        # Refuse instead of silently skipping intermediate data.
        raise ValueError("Update interval too large; choose a nearer end and run in stages")
    return {
        "status": "NYC311_OVERLAP_WINDOW_PLAN",
        "start_inclusive": _format(lower),
        "end_exclusive": _format(upper),
        "previous_checkpoint": _format(watermark),
        "overlap_hours": overlap_hours,
        "checkpoint_promoted": False,
        "execution": "manual_only",
        "limitations": [
            "Reprocessing repeated requests is expected; SQLite reconciler is idempotent.",
            "The source is mutable, so offset paging can still skip or repeat records.",
            "Overlap does not recover updates delayed beyond the replay horizon.",
            "A checkpoint remains an operational watermark, not proof of complete capture.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--database", type=Path, default=Path("local_data/nyc311_updates.sqlite"))
    p.add_argument("--end", required=True, help="Exclusive UTC upper bound")
    p.add_argument("--overlap-hours", type=int, default=48)
    p.add_argument("--max-window-hours", type=int, default=168)
    args = p.parse_args()
    print(json.dumps(plan(args.database, end=args.end,
                          overlap_hours=args.overlap_hours,
                          max_window_hours=args.max_window_hours), indent=2))


if __name__ == "__main__":
    main()
