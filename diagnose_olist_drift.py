"""Read-only Olist cohort diagnostics for temporal drift and feature provenance.

Uses retrospective delivery outcomes for analysis, never as prediction features.
Reports aggregates only; does not train, tune or score a model.
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from audit_olist import classify_delivery, parse_date

# Fixed to the boundaries used by the first Olist baseline; no re-splitting.
TRAIN_END = datetime.fromisoformat("2018-04-15T20:12:35")
VALID_END = datetime.fromisoformat("2018-06-21T08:29:29")
MIN_GROUP = 100


def cohort_for(purchase):
    if purchase <= TRAIN_END:
        return "train"
    if purchase <= VALID_END:
        return "validation"
    return "test"


def promised_days(purchase, estimate):
    """Calendar days from purchase to estimated delivery (not actual duration)."""
    return (estimate.date() - purchase.date()).days


def band(days):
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


def summarize(counter):
    total = sum(value[0] for value in counter.values())
    return {
        key: {"orders": pair[0], "late": pair[1],
              "late_rate": round(pair[1] / pair[0], 6) if pair[0] else None,
              "share": round(pair[0] / total, 6) if total else None}
        for key, pair in sorted(counter.items())
    }


def add(counter, key, late):
    counter[key][0] += 1
    counter[key][1] += int(late)


def audit(folder):
    folder = Path(folder)
    customer_state = {}
    with (folder / "olist_customers_dataset.csv").open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"customer_id", "customer_state"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing customer columns")
        for row in reader:
            key = row["customer_id"]
            if not key or key in customer_state:
                raise ValueError("Duplicate or missing customer ID")
            customer_state[key] = (row.get("customer_state") or "").strip() or "UNKNOWN"

    monthly = defaultdict(lambda: [0, 0])
    cohorts = defaultdict(lambda: [0, 0])
    by_state = defaultdict(lambda: [0, 0])
    cohort_state = defaultdict(lambda: [0, 0])
    bands = defaultdict(lambda: [0, 0])
    cohort_bands = defaultdict(lambda: [0, 0])
    exclusion_reasons = Counter()
    state_counts = Counter()
    promise_days = defaultdict(list)
    seen = set()
    rows = 0
    with (folder / "olist_orders_dataset.csv").open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        needed = {"order_id", "customer_id", "order_status", "order_purchase_timestamp",
                  "order_delivered_customer_date", "order_estimated_delivery_date"}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError("Missing order columns")
        for row in reader:
            rows += 1
            key = row["order_id"]
            if not key or key in seen:
                raise ValueError("Duplicate or missing order ID")
            seen.add(key)
            if row["customer_id"] not in customer_state:
                raise ValueError("Order refers to unknown customer")
            reason, late = classify_delivery(row)
            exclusion_reasons[reason] += 1
            if reason != "eligible":
                continue
            purchase = parse_date(row["order_purchase_timestamp"])
            estimate = parse_date(row["order_estimated_delivery_date"])
            period = cohort_for(purchase)
            state = customer_state[row["customer_id"]]
            window = promised_days(purchase, estimate)
            interval = band(window)
            month = purchase.strftime("%Y-%m")
            add(monthly, month, late)
            add(cohorts, period, late)
            add(by_state, state, late)
            add(cohort_state, f"{period}|{state}", late)
            add(bands, interval, late)
            add(cohort_bands, f"{period}|{interval}", late)
            state_counts[state] += 1
            promise_days[period].append(window)

    if not cohorts:
        raise ValueError("No eligible deliveries")
    def promise_summary(period):
        values = sorted(promise_days[period])
        if not values:
            return {"n": 0}
        return {
            "n": len(values), "median_days": values[len(values) // 2],
            "p10_days": values[int((len(values) - 1) * 0.1)],
            "p90_days": values[int((len(values) - 1) * 0.9)]
        }
    prominent = {key for key, count in state_counts.items() if count >= MIN_GROUP}
    return {
        "status": "OLIST_TEMPORAL_DRIFT_AUDIT",
        "scope": "Retrospective completed-delivery aggregate diagnostics, no model fitting",
        "total_orders": rows,
        "eligibility": dict(sorted(exclusion_reasons.items())),
        "cohort_boundaries": {"train_end_inclusive": TRAIN_END.isoformat(),
                              "validation_end_inclusive": VALID_END.isoformat(),
                              "test": "after validation end"},
        "cohorts": summarize(cohorts),
        "monthly": summarize(monthly),
        "customer_states_overall": summarize(by_state),
        "customer_states_by_cohort": {
            k: v for k, v in summarize(cohort_state).items()
            if k.split("|", 1)[1] in prominent and v["orders"] >= MIN_GROUP
        },
        "estimated_delivery_promise_bands": summarize(bands),
        "promise_bands_by_cohort": summarize(cohort_bands),
        "promised_days_by_cohort": {
            name: promise_summary(name) for name in ("train", "validation", "test")
        },
        "feature_provenance_review": {
            "purchase_timestamp": "Candidate purchase-time feature; field from retrospective order export.",
            "customer_state": "Candidate purchase-time feature; customer record is a retrospective export.",
            "estimated_delivery_date": "Exists in export but no recorded creation timestamp proves it was available at purchase. Diagnostic only, not yet approved as feature.",
            "promised_days": "Derived from estimated date and purchase date; diagnostic only until provenance is verified.",
            "order_items_and_product_fields": "Not examined; purchase-time availability and join cardinality need checking.",
            "actual_delivery_timestamp": "Outcome label ONLY; never a prediction feature.",
            "reviews_and_shipment_progress": "Post-purchase outcomes; excluded from purchase-time features.",
        },
        "interpretation_limits": [
            "Groups and changing rates are descriptive, not causal explanations of drift.",
            "Low-volume monthly or customer-state groups are unstable; inspect counts.",
            "The original chronological test period has already been evaluated and cannot be claimed untouched.",
            "Do not select new features or tune a model using the test-period outcomes.",
            "The cohort excludes orders not marked delivered in the retrospective export.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output already exists; refusing overwrite")
        result = audit(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        p.exit(1, f"Olist drift audit refused: {exc}\n")


if __name__ == "__main__":
    main()
