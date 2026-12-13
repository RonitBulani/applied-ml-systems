"""Bounded, manual NYC 311 updated-record collector (no automatic checkpoint promotion).

This is a research/prototype change-feed probe, NOT guaranteed CDC. :updated_at
may change in bulk refreshes; source pagination is not a transactional snapshot.
Raw pages stay local to the runner. Output JSON contains aggregate metadata only.
"""
import argparse
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from collect_nyc311 import FIELDS, URL, fetch, json_bytes, safe_literal

TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?$")
SYSTEM_FIELDS = (":id", ":updated_at")
SCHEMA = 1


def timestamp(value):
    if not isinstance(value, str) or not TIMESTAMP.fullmatch(value):
        raise ValueError("Invalid update timestamp format")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    # Preserve original timestamp's lexical representation for Socrata cursor.
    return dt


def query(start, end, limit, cursor=None, offset=0):
    if timestamp(start) >= timestamp(end):
        raise ValueError("Start must precede end")
    if not 1 <= limit <= 1000:
        raise ValueError("Page size outside 1..1000")
    where = ":updated_at >= " + safe_literal(start) + " AND :updated_at < " + safe_literal(end)
    # Socrata :id is opaque and its collation may not match Python strings.
    # For small bounded diagnostics, offset pagination preserves API order.
    # It is NOT snapshot-consistent if rows change while paging.
    if cursor is not None:
        raise ValueError("Opaque :id keyset pagination is unsupported")
    if not isinstance(offset, int) or offset < 0 or offset > 5000:
        raise ValueError("Invalid bounded page offset")
    return {"$select": ",".join(SYSTEM_FIELDS + FIELDS), "$where": where,
            "$order": ":updated_at ASC, :id ASC", "$limit": str(limit),
            "$offset": str(offset)}


def cursor_of(record):
    ts, ident = record.get(":updated_at"), record.get(":id")
    timestamp(ts)
    if not isinstance(ident, str) or not ident or len(ident) > 100:
        raise ValueError("Missing/invalid system row ID")
    return ts, ident


def validate(records, last=None, start=None, end=None):
    if not isinstance(records, list):
        raise ValueError("Expected array of rows")
    previous = last
    seen_cursors = set()
    for rec in records:
        if not isinstance(rec, dict):
            raise ValueError("Non-object API row")
        cursor = cursor_of(rec)
        # Socrata system :id is an opaque identifier, not a Python-sortable key.
        # The API defines its ordering. Only enforce chronological ordering and
        # reject repeated cursors; do not compare :id strings lexicographically.
        if previous is not None:
            if timestamp(cursor[0]) < timestamp(previous[0]):
                raise ValueError("Decreasing update timestamp")
            if cursor == previous:
                raise ValueError("Repeated update cursor")
        if cursor in seen_cursors:
            raise ValueError("Duplicate cursor within API page")
        seen_cursors.add(cursor)
        if start is not None and not (timestamp(start) <= timestamp(cursor[0]) < timestamp(end)):
            raise ValueError("Row outside update interval")
        previous = cursor
    return previous


def run(start, end, output, *, page_size=250, max_rows=250, getter=fetch):
    """Create immutable local pages, return aggregate report. Never commits checkpoint."""
    timestamp(start)
    timestamp(end)
    if timestamp(start) >= timestamp(end):
        raise ValueError("Invalid interval")
    if not 1 <= max_rows <= 5000:
        raise ValueError("Manual safety limit max_rows must be 1..5000")
    if not 1 <= page_size <= 1000:
        raise ValueError("Page size must be 1..1000")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    last = None
    count = 0
    pages = []
    observed = set()
    observed_cursors = set()
    exhausted = False
    while count < max_rows:
        limit = min(page_size, max_rows - count)
        data = getter(query(start, end, limit, offset=count))
        if len(data) > limit:
            raise ValueError("Response exceeded requested page size")
        new_last = validate(data, last, start, end)
        if not data:
            exhausted = True
            break
        for record in data:
            position = cursor_of(record)
            if position in observed_cursors:
                raise ValueError("Repeated update cursor across pages")
            observed_cursors.add(position)
            key = record.get("unique_key")
            if not isinstance(key, str) or not key:
                raise ValueError("Missing request key")
            if key in observed:
                raise ValueError("Duplicate request key in bounded update window")
            observed.add(key)
        payload = b"".join(json_bytes({k: row.get(k) for k in SYSTEM_FIELDS + FIELDS}) for row in data)
        name = f"page_{len(pages):05d}.jsonl"
        with (root / name).open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        pages.append({"file": name, "rows": len(data), "sha256": hashlib.sha256(payload).hexdigest()})
        count += len(data)
        last = new_last
        if len(data) < limit:
            exhausted = True
            break
    # A full final page is ambiguous. Never certify interval complete without an explicit empty page.
    if count == max_rows:
        exhausted = False
    result = {
        "status": "NYC311_MANUAL_UPDATE_PROBE",
        "schema_version": SCHEMA,
        "start_inclusive": start,
        "end_exclusive": end,
        "records": count,
        "unique_request_keys": len(observed),
        "pages": pages,
        "exhausted": exhausted,
        "capped": not exhausted,
        "last_cursor": list(last) if last else None,
        "checkpoint_proposal": end if exhausted else None,
        "checkpoint_promoted": False,
        "limitations": [
            "Prototype only: :updated_at may reset during source bulk replacement.",
            "Offset pagination may miss/duplicate rows if source updates during the run.",
            "No transactionally consistent API snapshot or missed-update guarantee.",
            "Checkpoint is a candidate only; must be durably reconciled before use.",
            "No historical version comparison or persistent storage integration.",
            "Capped results are not a complete update interval.",
        ],
    }
    with (root / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--page-size", type=int, default=250)
    parser.add_argument("--max-rows", type=int, default=250)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "start": args.start, "end": args.end,
                          "output": str(args.output), "writes": False}, indent=2))
        return
    try:
        result = run(args.start, args.end, args.output, page_size=args.page_size,
                     max_rows=args.max_rows)
        # Print aggregate-only fields: not the page names/hashes or source identifiers.
        print(json.dumps({k: result[k] for k in ("status", "records", "exhausted", "capped",
                                                 "checkpoint_proposal", "checkpoint_promoted")}, indent=2))
    except (ValueError, OSError) as e:
        parser.exit(1, "Update probe refused: " + str(e) + "\n")


if __name__ == "__main__":
    main()
