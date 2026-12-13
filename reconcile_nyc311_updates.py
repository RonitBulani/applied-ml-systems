"""Reconcile verified NYC 311 update-probe pages into a local SQLite revision store.

Manual-only. Watermark advancement requires explicit opt-ins, verified uncapped
batch, continuity and a transaction. This is NOT guaranteed CDC: source offset
pagination has no transactional snapshot. Replaying a batch is idempotent.
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from collect_nyc311 import FIELDS, json_bytes
from collect_nyc311_updates import SYSTEM_FIELDS, timestamp

ALL_FIELDS = SYSTEM_FIELDS + FIELDS


def _digest(row):
    return hashlib.sha256(json_bytes(row)).hexdigest()


def _load_verified(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "NYC311_MANUAL_UPDATE_PROBE" or manifest.get("schema_version") != 1:
        raise ValueError("Not a supported incremental collection manifest")
    if manifest.get("checkpoint_promoted") is not False:
        raise ValueError("Collector must not have promoted checkpoint")
    start, end = manifest["start_inclusive"], manifest["end_exclusive"]
    if timestamp(start) >= timestamp(end):
        raise ValueError("Invalid manifest interval")
    pages = manifest["pages"]
    rows = []
    seen = set()
    for index, page in enumerate(pages):
        expected_name = f"page_{index:05d}.jsonl"
        if page.get("file") != expected_name:
            raise ValueError("Non-canonical page name or sequence")
        raw = (directory / expected_name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != page.get("sha256"):
            raise ValueError("Page checksum mismatch")
        parsed = [json.loads(line) for line in raw.splitlines()]
        if not parsed or len(parsed) != page.get("rows"):
            raise ValueError("Page row count mismatch")
        if raw != b"".join(json_bytes(item) for item in parsed):
            raise ValueError("Non-canonical JSONL page")
        for item in parsed:
            if not isinstance(item, dict) or set(item) != set(ALL_FIELDS):
                raise ValueError("Unexpected row fields")
            key = item["unique_key"]
            if not isinstance(key, str) or not key:
                raise ValueError("Missing unique request key")
            ts = item[":updated_at"]
            if not (timestamp(start) <= timestamp(ts) < timestamp(end)):
                raise ValueError("Update timestamp outside manifest interval")
            if key in seen:
                raise ValueError("Duplicate request key in batch")
            seen.add(key)
            rows.append(item)
    if len(rows) != manifest["records"] or len(seen) != manifest["unique_request_keys"]:
        raise ValueError("Manifest totals disagree with pages")
    if manifest.get("capped") == manifest.get("exhausted"):
        raise ValueError("Manifest completion flags inconsistent")
    if manifest.get("checkpoint_proposal") != (end if manifest["exhausted"] else None):
        raise ValueError("Untrusted checkpoint proposal")
    return manifest, rows


def reconcile(collection, database, *, execute=False, advance_checkpoint=False,
              bootstrap_checkpoint=False, accept_offset_risk=False):
    collection, database = Path(collection), Path(database)
    manifest, rows = _load_verified(collection)  # validate before opening database
    if bootstrap_checkpoint and not advance_checkpoint:
        raise ValueError("Bootstrap is only valid with checkpoint advancement")
    if advance_checkpoint:
        if not execute:
            raise ValueError("Advancing a checkpoint requires --execute")
        if not accept_offset_risk:
            raise ValueError("Explicit acknowledgement of offset-pagination risk required")
        if not manifest["exhausted"] or manifest["capped"]:
            raise ValueError("Cannot advance checkpoint from incomplete or capped collection")
    info = {"status": "NYC311_SQLITE_RECONCILIATION", "records": len(rows),
            "capped": manifest["capped"], "checkpoint_promoted": False,
            "database": str(database)}
    if not execute:
        return {**info, "status": "DRY_RUN", "writes": False}
    database.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        # Create tables before opening the atomic reconciliation transaction.
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS current_requests (
                request_id TEXT PRIMARY KEY,
                source_updated_at TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS revisions (
                request_id TEXT NOT NULL,
                payload_sha256 TEXT NOT NULL,
                source_updated_at TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (request_id, payload_sha256)
            );
            CREATE TABLE IF NOT EXISTS applied_batches (
                manifest_sha256 TEXT PRIMARY KEY,
                records INTEGER NOT NULL,
                capped INTEGER NOT NULL,
                start_inclusive TEXT NOT NULL,
                end_exclusive TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS update_checkpoint (
                stream TEXT PRIMARY KEY CHECK (stream = 'nyc311_updates'),
                end_exclusive TEXT NOT NULL,
                manifest_sha256 TEXT NOT NULL
            );
        """)
        connection.execute("BEGIN IMMEDIATE")
        manifest_sha = hashlib.sha256((collection / "manifest.json").read_bytes()).hexdigest()
        existing = connection.execute(
            "SELECT end_exclusive FROM update_checkpoint WHERE stream='nyc311_updates'"
        ).fetchone()
        if advance_checkpoint:
            if existing is None and not bootstrap_checkpoint:
                raise ValueError("First checkpoint requires explicit --bootstrap-checkpoint")
            if existing is not None:
                previous_end = timestamp(existing[0])
                if timestamp(manifest["start_inclusive"]) > previous_end:
                    raise ValueError("Checkpoint would skip an update interval")
                if timestamp(manifest["end_exclusive"]) <= previous_end:
                    raise ValueError("Checkpoint must move strictly forwards")
        already_applied = connection.execute(
            "SELECT 1 FROM applied_batches WHERE manifest_sha256=?", (manifest_sha,)
        ).fetchone() is not None
        if already_applied and not advance_checkpoint:
            connection.commit()
            return {**info, "already_applied": True, "new": 0, "changed": 0,
                    "unchanged": len(rows), "stale": 0, "writes": False}
        new = changed = unchanged = stale = 0
        for item in ([] if already_applied else rows):
            key = item["unique_key"]
            payload = json_bytes(item).decode("utf-8").rstrip("\n")
            digest = _digest(item)
            updated = item[":updated_at"]
            current = connection.execute(
                "SELECT source_updated_at,payload_sha256 FROM current_requests WHERE request_id=?",
                (key,)).fetchone()
            if current and timestamp(updated) < timestamp(current[0]):
                stale += 1
                continue
            if current and current[1] == digest:
                unchanged += 1
                continue
            if current and timestamp(updated) == timestamp(current[0]):
                # A tied timestamp with different payload cannot be reliably
                # ordered. Refuse to overwrite current state arbitrarily.
                raise ValueError("Conflicting payload at identical update timestamp")
            connection.execute(
                "INSERT OR IGNORE INTO revisions(request_id,payload_sha256,source_updated_at,payload_json)"
                " VALUES (?,?,?,?)", (key, digest, updated, payload))
            connection.execute(
                "INSERT INTO current_requests(request_id,source_updated_at,payload_sha256,payload_json)"
                " VALUES (?,?,?,?) ON CONFLICT(request_id) DO UPDATE SET "
                "source_updated_at=excluded.source_updated_at,"
                "payload_sha256=excluded.payload_sha256,payload_json=excluded.payload_json",
                (key, updated, digest, payload))
            if current:
                changed += 1
            else:
                new += 1
        if not already_applied:
            connection.execute(
                "INSERT INTO applied_batches VALUES (?,?,?,?,?)",
                (manifest_sha, len(rows), int(manifest["capped"]),
                 manifest["start_inclusive"], manifest["end_exclusive"]))
        if advance_checkpoint:
            connection.execute(
                "INSERT INTO update_checkpoint(stream,end_exclusive,manifest_sha256) "
                "VALUES ('nyc311_updates',?,?) "
                "ON CONFLICT(stream) DO UPDATE SET "
                "end_exclusive=excluded.end_exclusive,manifest_sha256=excluded.manifest_sha256",
                (manifest["end_exclusive"], manifest_sha))
        connection.commit()
        return {**info, "already_applied": already_applied, "new": new,
                "changed": changed, "unchanged": len(rows) if already_applied else unchanged,
                "stale": stale, "writes": True,
                "checkpoint_promoted": advance_checkpoint,
                "checkpoint_value": manifest["end_exclusive"] if advance_checkpoint else
                    (existing[0] if existing else None),
                "checkpoint_note": "Operational watermark only; offset pagination is not snapshot-consistent."}
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--database", type=Path, default=Path("local_data/nyc311_updates.sqlite"))
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--advance-checkpoint", action="store_true",
                        help="Explicitly record verified interval end as operational watermark")
    parser.add_argument("--bootstrap-checkpoint", action="store_true",
                        help="Explicitly authorise creation of first watermark")
    parser.add_argument("--accept-offset-pagination-risk", action="store_true",
                        help="Acknowledge missed changes remain possible during API pagination")
    args = parser.parse_args()
    print(json.dumps(reconcile(
        args.collection, args.database, execute=args.execute,
        advance_checkpoint=args.advance_checkpoint,
        bootstrap_checkpoint=args.bootstrap_checkpoint,
        accept_offset_risk=args.accept_offset_pagination_risk), indent=2))


if __name__ == "__main__":
    main()
