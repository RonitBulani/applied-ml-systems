"""Read-only Olist feature-availability and order-join audit. Aggregates only."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from audit_olist import classify_delivery, parse_date

COLUMNS = {
    "olist_orders_dataset.csv": {"order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_approved_at", "order_delivered_customer_date", "order_estimated_delivery_date"},
    "olist_customers_dataset.csv": {"customer_id", "customer_state"},
    "olist_order_items_dataset.csv": {"order_id", "order_item_id", "product_id", "seller_id", "shipping_limit_date", "price", "freight_value"},
    "olist_products_dataset.csv": {"product_id", "product_category_name", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"},
    "olist_sellers_dataset.csv": {"seller_id", "seller_state"},
}


def read_rows(folder, name):
    with (Path(folder) / name).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = COLUMNS[name] - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{name} missing columns {sorted(missing)}")
        yield from reader


def numeric_status(value):
    if not value or not value.strip():
        return "missing"
    try:
        number = float(value)
        if not math.isfinite(number):
            return "nonfinite"
        return "negative" if number < 0 else "valid"
    except ValueError:
        return "invalid"


def keyed(folder, name, column):
    entries = {}
    for row in read_rows(folder, name):
        key = row[column]
        if not key or key in entries:
            raise ValueError(f"{name}: duplicate/missing {column}")
        entries[key] = row
    return entries


def audit(folder):
    customers = keyed(folder, "olist_customers_dataset.csv", "customer_id")
    products = keyed(folder, "olist_products_dataset.csv", "product_id")
    sellers = keyed(folder, "olist_sellers_dataset.csv", "seller_id")
    orders = keyed(folder, "olist_orders_dataset.csv", "order_id")
    eligible = set()
    eligibility, issues, items_per_order = Counter(), Counter(), Counter()
    sellers_per_order = defaultdict(set)
    seen_item_ids = defaultdict(set)
    for row in orders.values():
        reason, _ = classify_delivery(row)
        eligibility[reason] += 1
        if reason == "eligible":
            eligible.add(row["order_id"])
        if row["customer_id"] not in customers:
            issues["orders_unknown_customer"] += 1
        approval = row["order_approved_at"]
        if not approval.strip():
            issues["orders_missing_approval_timestamp"] += 1
        elif parse_date(approval) is None:
            issues["orders_invalid_approval_timestamp"] += 1
        elif (parse_date(row["order_purchase_timestamp"]) is not None
              and parse_date(approval) < parse_date(row["order_purchase_timestamp"])):
            issues["orders_approval_before_purchase"] += 1
    for row in products.values():
        for field in ("product_category_name", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"):
            status = ("missing" if not row[field].strip() else "present") if field == "product_category_name" else numeric_status(row[field])
            if status not in ("valid", "present"):
                issues[f"{field}_{status}"] += 1
    for row in sellers.values():
        if not row["seller_state"].strip():
            issues["seller_state_missing"] += 1
    item_rows = 0
    eligible_item_rows = 0
    for row in read_rows(folder, "olist_order_items_dataset.csv"):
        item_rows += 1
        order = row["order_id"]
        items_per_order[order] += 1
        eligible_item_rows += int(order in eligible)
        item_id = row["order_item_id"]
        if not item_id or item_id in seen_item_ids[order]:
            issues["duplicate_or_missing_order_item_ids"] += 1
        seen_item_ids[order].add(item_id)
        for field, source in (("order_id", orders), ("product_id", products), ("seller_id", sellers)):
            if row[field] not in source:
                issues[f"items_unknown_{field}"] += 1
        sellers_per_order[order].add(row["seller_id"])
        for field in ("price", "freight_value"):
            status = numeric_status(row[field])
            if status != "valid":
                issues[f"{field}_{status}"] += 1
        shipping = row["shipping_limit_date"]
        if not shipping.strip():
            issues["shipping_limit_missing"] += 1
        elif parse_date(shipping) is None:
            issues["shipping_limit_invalid"] += 1

    eligible_with_items = eligible.intersection(items_per_order)
    counts = Counter()
    for order in eligible_with_items:
        n = items_per_order[order]
        counts["1" if n == 1 else "2" if n == 2 else "3-5" if n <= 5 else "6+"] += 1
    return {
        "status": "OLIST_FEATURE_JOIN_AUDIT",
        "scope": "Five source CSVs; aggregates only, no model training",
        "tables": {"orders": len(orders), "customers": len(customers),
                   "order_items": item_rows, "products": len(products), "sellers": len(sellers)},
        "target_eligibility": dict(sorted(eligibility.items())),
        "joins": {
            "all_orders_without_items": len(orders.keys() - items_per_order.keys()),
            "eligible_delivered_orders": len(eligible),
            "eligible_orders_with_items": len(eligible_with_items),
            "eligible_orders_without_items": len(eligible - items_per_order.keys()),
            "item_rows_in_eligible_orders": eligible_item_rows,
            "eligible_orders_with_multiple_sellers": sum(len(sellers_per_order[o]) > 1 for o in eligible_with_items),
            "eligible_item_count_bands": dict(sorted(counts.items())),
            "modelling_grain": "Aggregate order_items by order_id before joining labels; never treat each item as an independent order",
        },
        "quality_issues": dict(sorted(issues.items())),
        "provenance_review": {
            "purchase_timestamp_and_customer_state": "Candidate features; exact point-in-time state not independently established",
            "item_count_price_freight": "Candidate only if final cart and charges were available at purchase",
            "product_dimensions_category": "Candidate only if product information existed at purchase; no catalog history",
            "seller_state": "Candidate only if seller assignment and location were known at purchase",
            "estimated_delivery_date": "Potentially useful promise, but creation timestamp is absent; not approved as a feature",
            "shipping_limit_date": "Not proven available at purchase; exclude pending provenance evidence",
            "order_approved_at": "May follow purchase; exclude",
            "delivery_timestamp_and_status": "Label/eligibility ONLY, never predictive features",
            "reviews": "Post-purchase; exclude",
        },
        "limitations": [
            "Field presence does not establish point-in-time availability.",
            "Aggregates are descriptive and do not approve any candidate feature.",
            "Do not tune against previously examined June-August 2018 outcomes.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite existing output")
        result = audit(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        p.exit(1, f"Olist feature audit refused: {exc}\n")


if __name__ == "__main__":
    main()
