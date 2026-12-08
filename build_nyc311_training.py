"""Build a conservative NYC 311 closed-request training table from verified local collections.

The target describes closure observed at extraction, not an as-of-creation snapshot.
Non-closed and inconsistent records are excluded from this v1 training dataset.
No incident address, request ID or raw source descriptions appear in CSV output.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

FEATURES = ["created_date", "complaint_type", "borough", "channel", "hour", "weekday", "month", "over_72h"]
SOURCE_FIELDS = {"unique_key", "created_date", "closed_date", "status", "complaint_type", "borough", "open_data_channel_type"}


def read_collection(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    spec = json.loads((folder / "collection_spec.json").read_text(encoding="utf-8"))
    if manifest.get("spec") != spec or manifest.get("status") != "NYC311_COLLECTION_COMPLETED":
        raise ValueError("Manifest/spec/status mismatch")
    if not manifest.get("exhausted") or manifest.get("capped"):
        raise ValueError("Refusing incomplete or capped collection")
    if not SOURCE_FIELDS.issubset(set(spec.get("fields", []))):
        raise ValueError("Required source fields missing")
    records = []
    count = 0
    for i, page in enumerate(manifest["pages"]):
        name = f"page_{i:05d}.jsonl"
        if page.get("file") != name:
            raise ValueError("Page sequence drift")
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != page["sha256"]:
            raise ValueError("Page checksum mismatch: " + name)
        batch = [json.loads(line) for line in data.splitlines() if line.strip()]
        if len(batch) != page["rows"]:
            raise ValueError("Page row count mismatch")
        records.extend(batch)
        count += len(batch)
    if count != manifest["rows"]:
        raise ValueError("Manifest total mismatch")
    return records, spec


def build(collections):
    accepted = []
    rejected = Counter()
    seen = set()
    windows = []
    for folder in collections:
        records, spec = read_collection(folder)
        windows.append([spec["start"], spec["end_exclusive"]])
        start, end = datetime.fromisoformat(spec["start"]), datetime.fromisoformat(spec["end_exclusive"])
        for r in records:
            key = r.get("unique_key")
            if not key or key in seen:
                raise ValueError("Duplicate/missing request ID across collections")
            seen.add(key)
            try:
                created = datetime.fromisoformat(r["created_date"])
            except (KeyError, TypeError, ValueError):
                rejected["bad_creation_time"] += 1
                continue
            if not start <= created < end:
                raise ValueError("Record creation time outside collection window")
            if r.get("status", "").casefold() != "closed":
                rejected["not_closed_in_current_snapshot"] += 1
                continue
            if not r.get("closed_date"):
                rejected["closed_without_timestamp"] += 1
                continue
            try:
                closed = datetime.fromisoformat(r["closed_date"])
            except (TypeError, ValueError):
                rejected["bad_closure_time"] += 1
                continue
            if closed < created:
                rejected["closure_before_creation"] += 1
                continue
            accepted.append({
                "created_date": created.isoformat(),
                "complaint_type": (r.get("complaint_type") or "UNKNOWN").strip(),
                "borough": (r.get("borough") or "UNKNOWN").strip(),
                "channel": (r.get("open_data_channel_type") or "UNKNOWN").strip(),
                "hour": created.hour, "weekday": created.weekday(), "month": created.month,
                "over_72h": int((closed - created) > timedelta(hours=72)),
            })
    accepted.sort(key=lambda x: (x["created_date"], x["complaint_type"], x["borough"], x["channel"]))
    return accepted, {"source_windows": windows, "input_rows": len(seen), "model_rows": len(accepted),
                      "positive_rows": sum(x["over_72h"] for x in accepted),
                      "excluded": dict(sorted(rejected.items())),
                      "limitation": "Completed-case model; current status is not as-of-creation status. Do not infer full-population risk."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, action="append", required=True, help="Repeat for multiple complete, disjoint local collections")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output_dir.exists():
            raise ValueError("Output directory exists; refusing overwrite")
        data, summary = build(args.collection)
        if not data:
            raise ValueError("No valid closed observations")
        args.output_dir.mkdir(parents=True, exist_ok=False)
        output = args.output_dir / "closed_requests.csv"
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FEATURES)
            writer.writeheader()
            writer.writerows(data)
        summary["csv_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"status": "NYC311_CLOSED_COHORT_BUILT", **summary}, indent=2))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        parser.exit(1, "Dataset build refused: " + str(e) + "\n")


if __name__ == "__main__":
    main()
