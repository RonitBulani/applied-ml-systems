"""Read-only NYC 311 72-hour label sensitivity audit.

Use existing verified NYC collection reader. Does not write row-level records, train
models, alter v1 reports, or claim a reconstructed as-of-creation snapshot.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from build_nyc311_training import read_collection


def parse_timestamp(value):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def duration_hours(start, end):
    """Require comparable clock conventions rather than discarding UTC offsets."""
    if (start.tzinfo is None) != (end.tzinfo is None):
        return None
    if start.tzinfo is not None:
        start = start.astimezone(timezone.utc)
        end = end.astimezone(timezone.utc)
    return (end - start).total_seconds() / 3600


def classify_v2(row, observation_at, hours=72):
    """Return (evidence_class, reason).

    For naive source timestamps, collection clock comparisons are not asserted
    to be timezone-correct near a threshold. Only definite resolved durations
    are classified from two compatible timestamps. Nonclosed >72h cases use a
    conservative *calendar-day* lower bound to avoid an ungrounded offset.
    """
    created = parse_timestamp(row.get("created_date"))
    closed = parse_timestamp(row.get("closed_date"))
    status = str(row.get("status") or "").strip().casefold()
    if created is None:
        return "unknown", "invalid_created_date"
    if observation_at is None:
        return "unknown", "invalid_observation_date"
    # Collection metadata is UTC; NYC source datetimes often lack offsets.
    # If clocks differ in kind, do not declare creation impossible from clocks.
    if (created.tzinfo is None) == (observation_at.tzinfo is None):
        age = duration_hours(created, observation_at)
        if age is not None and age < 0:
            return "unknown", "created_after_observation"
    if row.get("closed_date") and closed is None:
        return "unknown", "invalid_closed_date"
    if closed is not None:
        # Do not accept closure times after the collection snapshot. For naive
        # source dates versus UTC metadata, reject obvious future dates; the
        # near-boundary case remains uncertain rather than assuming a timezone.
        if (closed.tzinfo is None) == (observation_at.tzinfo is None):
            closure_age = duration_hours(closed, observation_at)
            if closure_age is not None and closure_age < 0:
                return "unknown", "closure_after_observation"
        elif closed.tzinfo is None and closed.date() >= observation_at.date():
            return "unknown", "closure_observation_timezone_uncertain"
        duration = duration_hours(created, closed)
        if duration is None:
            return "unknown", "mixed_timestamp_conventions"
        if duration < 0:
            return "unknown", "closure_before_creation"
        if status != "closed":
            return "unknown", "nonclosed_with_closed_date"
        return ("confirmed_over_72h", None) if duration > hours else ("confirmed_within_72h", None)
    if status == "closed":
        return "unknown", "closed_without_closed_date"
    # A nonclosed record may have been reopened; count only as assumed breach.
    # Require a generous gap (>4 calendar days) when source time is naive and
    # collection timestamp is UTC, independent of hours near the boundary.
    if created.tzinfo is None and observation_at.tzinfo is not None:
        if (observation_at.date() - created.date()).days >= 5:
            return "assumed_over_72h", "nonclosed_at_late_snapshot_reopening_unknown"
        return "unknown", "maturity_or_timezone_uncertain"
    age = duration_hours(created, observation_at)
    if age is not None and age > hours:
        return "assumed_over_72h", "nonclosed_at_late_snapshot_reopening_unknown"
    return "unknown", "outcome_not_mature"


def audit_collections(paths):
    reports = []
    for path in paths:
        folder = Path(path)
        records, spec = read_collection(folder)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        observed = parse_timestamp(manifest.get("collected_at_utc"))
        if observed is None:
            raise ValueError("Missing/invalid manifest collection time")
        counts, reasons = Counter(), Counter()
        seen = set()
        for row in records:
            key = row.get("unique_key")
            if not key or key in seen:
                raise ValueError("Duplicate or missing source request ID")
            seen.add(key)
            label, reason = classify_v2(row, observed)
            counts[label] += 1
            if reason:
                reasons[reason] += 1
        confirmed = counts["confirmed_over_72h"] + counts["confirmed_within_72h"]
        assumed = counts["assumed_over_72h"]
        reports.append({
            "collection": folder.name,
            "rows": len(records),
            "collected_at_utc": manifest["collected_at_utc"],
            "labels": dict(sorted(counts.items())),
            "reason_flags": dict(sorted(reasons.items())),
            "strict_known_n": confirmed,
            "strict_positive_rate": round(counts["confirmed_over_72h"] / confirmed, 6) if confirmed else None,
            "sensitivity_known_n": confirmed + assumed,
            "sensitivity_positive_rate": round((counts["confirmed_over_72h"] + assumed) / (confirmed + assumed), 6) if confirmed + assumed else None,
        })
    return {
        "status": "NYC311_V2_LABEL_SENSITIVITY_AUDIT",
        "purpose": "Retrospective label evidence comparison; not a feature snapshot or prospective validation",
        "strict_policy": "Only consistent valid recorded closed durations",
        "sensitivity_policy": "Strict policy plus separately marked nonclosed cases older than 72h (reopening unknown)",
        "timestamp_limitation": "Naive NYC source clock timezone unknown; nonclosed assumed labels use five-calendar-day minimum for naive-versus-UTC comparison",
        "collections": reports,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--collection", action="append", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True, help="Create only; cannot overwrite")
    args = ap.parse_args()
    report = audit_collections(args.collection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
