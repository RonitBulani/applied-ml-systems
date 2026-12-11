"""Olist outcome coverage audit by purchase month (read-only, aggregate-only).

Describes retrospective archive completeness; does not infer an export cutoff,
relabel undelivered orders, retrain models or alter prior v1 reports.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from audit_olist import classify_delivery, parse_date


def day_bin(days):
    if days < 0:
        return "negative"
    if days <= 7:
        return "0-7"
    if days <= 14:
        return "8-14"
    if days <= 30:
        return "15-30"
    if days <= 60:
        return "31-60"
    return "61+"


def rate(count, denominator):
    return round(count / denominator, 6) if denominator else None


def audit(folder):
    path = Path(folder) / "olist_orders_dataset.csv"
    by_month = defaultdict(lambda: {
        "statuses": Counter(), "eligibility": Counter(), "delivery_lag_bands": Counter(),
        "orders": 0, "purchase_missing_or_invalid": 0,
        "actual_delivery_missing_or_invalid": 0,
        "estimated_delivery_missing_or_invalid": 0,
        "delivered_status": 0, "eligible": 0, "eligible_late": 0,
        "estimate_before_purchase": 0,
        "delivery_lag_days": [],
    })
    seen = set()
    all_dates = []
    count = 0
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = {"order_id", "order_status", "order_purchase_timestamp",
                  "order_delivered_customer_date", "order_estimated_delivery_date"}
        if not fields.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing order columns: {sorted(fields - set(reader.fieldnames or []))}")
        for row in reader:
            count += 1
            key = row["order_id"]
            if not key or key in seen:
                raise ValueError("Duplicate or missing order ID")
            seen.add(key)
            purchased = parse_date(row["order_purchase_timestamp"])
            actual = parse_date(row["order_delivered_customer_date"])
            estimated = parse_date(row["order_estimated_delivery_date"])
            month = purchased.strftime("%Y-%m") if purchased is not None else "unknown_purchase_date"
            bucket = by_month[month]
            bucket["orders"] += 1
            if purchased is not None:
                all_dates.append(purchased)
            else:
                bucket["purchase_missing_or_invalid"] += 1
            if actual is None:
                bucket["actual_delivery_missing_or_invalid"] += 1
            if estimated is None:
                bucket["estimated_delivery_missing_or_invalid"] += 1
            status = row["order_status"].strip().lower() or "unknown"
            bucket["statuses"][status] += 1
            if status == "delivered":
                bucket["delivered_status"] += 1
            reason, late = classify_delivery(row)
            bucket["eligibility"][reason] += 1
            if reason == "eligible":
                bucket["eligible"] += 1
                bucket["eligible_late"] += int(late)
                days = (actual.date() - purchased.date()).days
                bucket["delivery_lag_bands"][day_bin(days)] += 1
                bucket["delivery_lag_days"].append(days)
            if purchased is not None and estimated is not None and estimated.date() < purchased.date():
                bucket["estimate_before_purchase"] += 1

    def make_month(row):
        total = row["orders"]
        completed = row["eligible"]
        values = sorted(row.pop("delivery_lag_days"))
        return {
            **row,
            "statuses": dict(sorted(row["statuses"].items())),
            "eligibility": dict(sorted(row["eligibility"].items())),
            "delivery_lag_bands": dict(sorted(row["delivery_lag_bands"].items())),
            "eligible_share_of_all_orders": rate(completed, total),
            "late_rate_among_eligible": rate(row["eligible_late"], completed),
            "missing_actual_share_of_all_orders": rate(row["actual_delivery_missing_or_invalid"], total),
            "delivery_lag_median_days": values[len(values) // 2] if values else None,
            "delivery_lag_p90_days": values[int((len(values) - 1) * 0.9)] if values else None,
        }

    months = {month: make_month(row) for month, row in sorted(by_month.items())}
    if not months:
        raise ValueError("No orders in archive")
    return {
        "status": "OLIST_OUTCOME_COVERAGE_AUDIT_V1",
        "scope": "All orders and final statuses, grouped by purchase month; descriptive only",
        "order_rows": count,
        "purchase_date_min": min(all_dates).isoformat() if all_dates else None,
        "purchase_date_max": max(all_dates).isoformat() if all_dates else None,
        "archive_snapshot_timestamp": None,
        "archive_snapshot_timestamp_note": "Not provided by the CSV; latest observed purchase is not a verified extraction cutoff.",
        "months": months,
        "interpretation_notes": [
            "Retrospective final statuses are not point-in-time status snapshots.",
            "Undelivered orders are NOT counted as on-time or late.",
            "Missing actual delivery timestamps may be expected for non-delivered statuses.",
            "Delivered-only late rates can be biased by incomplete follow-up of later purchases.",
            "Delivery lag summarizes only eligible delivered orders, not censored outcomes.",
            "No claimed knowledge of export/observation cutoff; inability to prove censoring is noted.",
            "Do not tune existing models using June-August 2018 outcome patterns.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output exists; refusing to overwrite")
        result = audit(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        p.exit(1, f"Olist outcome-coverage audit refused: {exc}\n")


if __name__ == "__main__":
    main()
