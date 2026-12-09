"""Read-only audit of Olist's four core CSVs before purchase-time modelling."""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

REQUIRED = {
    "olist_orders_dataset.csv": {"order_id", "customer_id", "order_status", "order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"},
    "olist_customers_dataset.csv": {"customer_id", "customer_state", "customer_zip_code_prefix"},
    "olist_order_items_dataset.csv": {"order_id", "product_id"},
    "olist_products_dataset.csv": {"product_id"},
}


def read_rows(directory, filename):
    path = directory / filename
    if not path.is_file():
        raise ValueError(f"Required file not found: {filename}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED[filename] - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{filename} missing columns: {sorted(missing)}")
        yield from reader


def parse_date(value):
    try:
        return datetime.fromisoformat(value.strip()) if value and value.strip() else None
    except ValueError:
        return None


def classify_delivery(row):
    """Evaluate a delivered order using calendar dates, not clock times."""
    if row["order_status"].strip().lower() != "delivered":
        return "not_delivered_status", None
    purchased = parse_date(row["order_purchase_timestamp"])
    actual = parse_date(row["order_delivered_customer_date"])
    estimated = parse_date(row["order_estimated_delivery_date"])
    if purchased is None:
        return "missing_or_invalid_purchase", None
    if actual is None:
        return "missing_or_invalid_actual_delivery", None
    if estimated is None:
        return "missing_or_invalid_estimate", None
    if actual < purchased:
        return "delivery_before_purchase", None
    if estimated.date() < purchased.date():
        return "estimate_before_purchase", None
    return "eligible", actual.date() > estimated.date()


def audit(folder):
    folder = Path(folder)
    customers, products, order_ids = set(), set(), set()
    customer_count = product_count = 0
    duplicate_customers = duplicate_products = 0
    missing_location = 0
    for row in read_rows(folder, "olist_customers_dataset.csv"):
        customer_count += 1
        key = row["customer_id"]
        duplicate_customers += int(not key or key in customers)
        customers.add(key)
        missing_location += int(not row["customer_state"].strip() or not row["customer_zip_code_prefix"].strip())
    for row in read_rows(folder, "olist_products_dataset.csv"):
        product_count += 1
        key = row["product_id"]
        duplicate_products += int(not key or key in products)
        products.add(key)
    items, unmatched_products = 0, 0
    item_orders = Counter()
    for row in read_rows(folder, "olist_order_items_dataset.csv"):
        items += 1
        item_orders[row["order_id"]] += 1
        unmatched_products += int(row["product_id"] not in products)
    orders = duplicate_orders = unknown_customers = eligible = late = 0
    statuses, reasons, years = Counter(), Counter(), Counter()
    for row in read_rows(folder, "olist_orders_dataset.csv"):
        orders += 1
        key = row["order_id"]
        duplicate_orders += int(not key or key in order_ids)
        order_ids.add(key)
        unknown_customers += int(row["customer_id"] not in customers)
        statuses[row["order_status"].strip().lower() or "unknown"] += 1
        reason, is_late = classify_delivery(row)
        reasons[reason] += 1
        if reason == "eligible":
            eligible += 1
            late += int(is_late)
            years[str(parse_date(row["order_purchase_timestamp"]).year)] += 1
    return {
        "status": "OLIST_RAW_DATA_AUDIT",
        "scope": "Four core CSVs; other five source CSVs not assessed",
        "tables": {"orders": orders, "customers": customer_count, "order_items": items, "products": product_count},
        "integrity": {
            "duplicate_or_missing_order_ids": duplicate_orders,
            "duplicate_or_missing_customer_ids": duplicate_customers,
            "duplicate_or_missing_product_ids": duplicate_products,
            "orders_with_unknown_customer": unknown_customers,
            "items_with_unknown_order": sum(n for k, n in item_orders.items() if k not in order_ids),
            "items_with_unknown_product": unmatched_products,
            "orders_without_items": len(order_ids - set(item_orders)),
            "customers_missing_state_or_zip_prefix": missing_location,
        },
        "order_status_counts": dict(sorted(statuses.items())),
        "target_eligibility": dict(sorted(reasons.items())),
        "eligible_delivered_orders": eligible,
        "late_delivered_orders": late,
        "late_rate": round(late / eligible, 6) if eligible else None,
        "eligible_purchase_year_counts": dict(sorted(years.items())),
        "target_definition": "actual delivery DATE later than estimated delivery DATE",
        "prediction_time": "order purchase (delivery timestamps used only to derive labels)",
        "limitations": [
            "Completed deliveries only: selection bias remains.",
            "Order-item, estimated-delivery and other fields need purchase-time provenance checks before feature use.",
            "This audit does not train or validate a prediction model.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, default=None, help="Optional new JSON report; never overwrite")
    args = parser.parse_args()
    try:
        result = json.dumps(audit(args.data_dir), indent=2) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as output:
                output.write(result)
        print(result, end="")
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Olist audit refused: {exc}\n")


if __name__ == "__main__":
    main()
