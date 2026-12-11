"""Read-only audit of Olist's estimated delivery promises by purchase month.

Uses all order statuses and a separately defined eligible-delivery subset.
Only aggregate output; no training, test rescoring, model selection or record IDs.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from audit_olist import classify_delivery, parse_date

BANDS = ("invalid", "00-07", "08-14", "15-21", "22-30", "31+")


def promise_band(days):
    if days < 0:
        return "invalid"
    if days <= 7:
        return "00-07"
    if days <= 14:
        return "08-14"
    if days <= 21:
        return "15-21"
    if days <= 30:
        return "22-30"
    return "31+"


def quantile(values, p):
    if not values:
        return None
    return sorted(values)[int((len(values) - 1) * p)]


def summarize(values, bands, late_counts=None):
    n = len(values)
    result = {
        "orders_with_usable_promise": n,
        "median_promise_days": quantile(values, 0.5),
        "p10_promise_days": quantile(values, 0.1),
        "p90_promise_days": quantile(values, 0.9),
        "band_counts": {name: bands[name] for name in BANDS},
        "band_shares": {
            name: round(bands[name] / n, 6) if n else None
            for name in BANDS
        },
    }
    if late_counts is not None:
        result["late_by_band"] = {
            name: late_counts[name] for name in BANDS
        }
        result["late_rate_among_eligible_by_band"] = {
            name: (round(late_counts[name] / bands[name], 6)
                   if bands[name] else None)
            for name in BANDS
        }
    return result


def audit(folder):
    path = Path(folder) / "olist_orders_dataset.csv"
    month_data = defaultdict(lambda: {
        "all": [], "eligible": [],
        "all_bands": Counter(), "eligible_bands": Counter(),
        "eligible_late": Counter(), "order_statuses": Counter(),
        "missing_or_invalid_purchase": 0,
        "missing_or_invalid_estimate": 0,
        "estimate_at_midnight": 0,
        "orders": 0,
    })
    seen = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"order_id", "order_status", "order_purchase_timestamp",
                    "order_delivered_customer_date", "order_estimated_delivery_date"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Orders missing required columns: {sorted(missing)}")
        for row in reader:
            key = row["order_id"]
            if not key or key in seen:
                raise ValueError("Duplicate or missing order ID")
            seen.add(key)
            purchase = parse_date(row["order_purchase_timestamp"])
            estimate = parse_date(row["order_estimated_delivery_date"])
            month = purchase.strftime("%Y-%m") if purchase else "unknown"
            data = month_data[month]
            data["orders"] += 1
            data["order_statuses"][row["order_status"].strip().lower() or "unknown"] += 1
            if purchase is None:
                data["missing_or_invalid_purchase"] += 1
            if estimate is None:
                data["missing_or_invalid_estimate"] += 1
            if estimate is not None and estimate.time() == datetime.min.time():
                data["estimate_at_midnight"] += 1
            if purchase is None or estimate is None:
                continue
            days = (estimate.date() - purchase.date()).days
            bucket = promise_band(days)
            data["all"].append(days)
            data["all_bands"][bucket] += 1
            reason, is_late = classify_delivery(row)
            if reason == "eligible":
                data["eligible"].append(days)
                data["eligible_bands"][bucket] += 1
                data["eligible_late"][bucket] += int(is_late)

    monthly = {}
    for month, data in sorted(month_data.items()):
        all_stats = summarize(data["all"], data["all_bands"])
        eligible_stats = summarize(data["eligible"], data["eligible_bands"],
                                   data["eligible_late"])
        if sum(all_stats["band_counts"].values()) != all_stats["orders_with_usable_promise"]:
            raise ValueError("All-status band reconciliation failed")
        if sum(eligible_stats["band_counts"].values()) != eligible_stats["orders_with_usable_promise"]:
            raise ValueError("Eligible-status band reconciliation failed")
        monthly[month] = {
            "orders_all_statuses": data["orders"],
            "status_counts": dict(sorted(data["order_statuses"].items())),
            "missing_or_invalid_purchase": data["missing_or_invalid_purchase"],
            "missing_or_invalid_estimated_date": data["missing_or_invalid_estimate"],
            "estimated_date_midnight_count": data["estimate_at_midnight"],
            "all_statuses": all_stats,
            "eligible_delivered_only": eligible_stats,
        }
    return {
        "status": "OLIST_ESTIMATED_PROMISE_DIAGNOSTIC_V1",
        "scope": "Purchase-month aggregates, all orders plus eligible delivered subset",
        "total_orders": len(seen),
        "months": monthly,
        "source_documentation": {
            "url": "https://github.com/aduverger/olist/blob/master/data/README.md",
            "description": "Mirrors Olist data dictionary describing estimated date as informed at purchase",
            "provenance_interpretation": (
                "Documentation supports the field's checkout-time meaning; "
                "retrospective immutability is not independently proved."
            ),
        },
        "restrictions": [
            "All-status promise distributions are descriptive; outcome rates only use eligible delivered orders.",
            "June-August 2018 was already examined, so its outcome statistics are not valid for new model selection.",
            "No fresh model is fitted or scored.",
            "A source-system event history would be needed to prove no promise revisions.",
            "Data capture/export timestamp has not been established.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite existing report")
        result = audit(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({
            "status": result["status"],
            "total_orders": result["total_orders"],
            "output": str(args.output),
            "months": len(result["months"]),
            "note": "Full aggregate report saved; previous experiments unchanged.",
        }, indent=2))
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        p.exit(1, f"Olist promise audit refused: {exc}\n")


if __name__ == "__main__":
    main()
