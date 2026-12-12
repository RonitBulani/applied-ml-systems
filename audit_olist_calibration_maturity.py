"""Audit Olist preceding-month calibration cohort maturity without fitting a model.

For five fixed development validation cutoffs, count all source orders bought
in the preceding month, their retrospective final status, eventual delivered
labels and whether delivery completed before the cutoff. Keep all-order and
eventually delivered denominators distinct. Never infer as-of status from
the retrospective status column or an unknown archive extraction date.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from audit_olist import classify_delivery, parse_date
from evaluate_olist_windows import VALIDATION_MONTHS
from evaluate_olist_temporal_calibration import previous_month


def ratio(numerator, denominator):
    return round(numerator / denominator, 6) if denominator else None


def count_cohort(orders, month):
    cutoff = datetime.strptime(month, "%Y-%m")
    previous = previous_month(month)
    members = [r for r in orders if r["purchase"] is not None
               and r["purchase"].strftime("%Y-%m") == previous]
    stats = Counter()
    statuses = Counter()
    for r in members:
        stats["all_purchased_orders"] += 1
        statuses[r["status"]] += 1
        reason = r["reason"]
        if reason == "eligible":
            stats["eventually_eligible_delivered"] += 1
            stats["eventually_late"] += int(r["late"])
            if r["actual"] < cutoff:
                stats["eligible_matured_by_cutoff"] += 1
                stats["eligible_matured_late"] += int(r["late"])
            else:
                stats["eligible_not_matured_at_cutoff"] += 1
                stats["eligible_not_matured_eventually_late"] += int(r["late"])
        elif r["status"] == "delivered":
            stats["retrospective_delivered_missing_valid_label"] += 1
        else:
            stats["retrospective_other_status"] += 1

    total = stats["all_purchased_orders"]
    eligible = stats["eventually_eligible_delivered"]
    matured = stats["eligible_matured_by_cutoff"]
    pending = stats["eligible_not_matured_at_cutoff"]
    if total != eligible + stats["retrospective_delivered_missing_valid_label"] + stats["retrospective_other_status"]:
        raise ValueError("All-order status accounting failed")
    if matured + pending != eligible:
        raise ValueError("Matured plus not-yet-matured eligibility accounting failed")

    return {
        "validation_month": month,
        "preceding_purchase_month": previous,
        "cutoff_exclusive": cutoff.isoformat(),
        "all_purchased_orders": total,
        "retrospective_final_status_counts": dict(sorted(statuses.items())),
        "eventually_eligible_delivered": eligible,
        "eventually_eligible_fraction_of_all_orders": ratio(eligible, total),
        "retrospective_delivered_missing_valid_label": stats["retrospective_delivered_missing_valid_label"],
        "retrospective_other_status": stats["retrospective_other_status"],
        "eligible_matured_by_cutoff": matured,
        "eligible_matured_fraction_of_eventually_eligible": ratio(matured, eligible),
        "eligible_matured_fraction_of_all_orders": ratio(matured, total),
        "eligible_not_matured_at_cutoff": pending,
        "eligible_not_matured_fraction_of_eventually_eligible": ratio(pending, eligible),
        "eligible_not_matured_fraction_of_all_orders": ratio(pending, total),
        "eventually_late_total": stats["eventually_late"],
        "eventual_late_rate_among_eligible": ratio(stats["eventually_late"], eligible),
        "eligible_matured_late": stats["eligible_matured_late"],
        "late_rate_among_matured_eligible": ratio(stats["eligible_matured_late"], matured),
        "eligible_not_matured_eventually_late": stats["eligible_not_matured_eventually_late"],
        "eventual_late_rate_among_not_yet_matured_eligible": ratio(stats["eligible_not_matured_eventually_late"], pending),
        "notes": [
            "Non-matured eligible counts use later-known delivery dates; not known labels at the cutoff.",
            "Retrospective final order_status cannot reconstruct precise statuses at the cutoff.",
            "Non-delivered retrospective orders have no defined on-time/late label in this study.",
        ],
    }


def audit(folder, months=VALIDATION_MONTHS):
    if tuple(months) != VALIDATION_MONTHS:
        raise ValueError("Only the five predeclared development validation months allowed")
    path = Path(folder) / "olist_orders_dataset.csv"
    seen = set()
    orders = []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"order_id", "order_status", "order_purchase_timestamp",
                    "order_delivered_customer_date", "order_estimated_delivery_date"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            key = row["order_id"]
            if not key or key in seen:
                raise ValueError("Duplicate or missing order ID")
            seen.add(key)
            reason, late = classify_delivery(row)
            orders.append({
                "purchase": parse_date(row["order_purchase_timestamp"]),
                "actual": parse_date(row["order_delivered_customer_date"]),
                "status": row["order_status"].strip().lower() or "unknown",
                "reason": reason,
                "late": int(late) if late is not None else None,
            })
    cohorts = [count_cohort(orders, month) for month in months]
    return {
        "status": "OLIST_PRECEDING_MONTH_CALIBRATION_MATURITY_AUDIT_V1",
        "scope": "Aggregate purchase-month cohort outcomes compared against historical validation-start cutoffs",
        "archive_order_count": len(seen),
        "archive_snapshot_time_established": False,
        "validation_months": list(months),
        "cohorts": cohorts,
        "interpretation": [
            "All orders purchased in the preceding calendar month are included in the denominator.",
            "Eventual delivery and lateness refer to information in the retrospective CSV, not facts available at the historical cutoff.",
            "Matured = actual delivered timestamp strictly before the validation-month start.",
            "Late-rate contrast between matured and eventually eligible late deliveries demonstrates selection, not a causal estimate.",
            "An as-of extraction of statuses and follow-up for all purchases is unavailable.",
            "No scoring, model fitting, MLflow changes or use of already examined June-August 2018 validation outcomes.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite an existing report")
        result = audit(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as dest:
            json.dump(result, dest, indent=2)
            dest.write("\n")
        print(json.dumps({
            "status": result["status"],
            "output": str(args.output),
            "cohorts": [{
                "validation_month": c["validation_month"],
                "all_purchased_orders": c["all_purchased_orders"],
                "eventually_eligible_delivered": c["eventually_eligible_delivered"],
                "eligible_matured_by_cutoff": c["eligible_matured_by_cutoff"],
                "eligible_not_matured_at_cutoff": c["eligible_not_matured_at_cutoff"],
                "eligible_matured_late": c["eligible_matured_late"],
            } for c in result["cohorts"]],
        }, indent=2))
    except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Olist maturity audit refused: {exc}\n")


if __name__ == "__main__":
    main()
