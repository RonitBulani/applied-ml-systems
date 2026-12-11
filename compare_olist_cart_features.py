"""Compare Olist cart features across the same historical development windows.

Exploratory research only: final-cart prices and seller associations are not proven
to be contemporaneous with the order-purchase timestamp. June-August 2018 omitted.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from audit_olist import parse_date
from evaluate_olist_windows import (
    FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices,
)
from train_olist_baseline import load_cases

CART_FEATURES = ("item_count", "item_price_total", "freight_total", "seller_count")


def nonnegative_number(text, field):
    try:
        value = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Missing or invalid {field}") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"Nonfinite or negative {field}")
    return value


def aggregate_items(folder):
    """Aggregate to order level, preventing a multi-item order becoming N labels."""
    aggregates = {}
    with (Path(folder) / "olist_order_items_dataset.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        reader = csv.DictReader(stream)
        required = {"order_id", "seller_id", "price", "freight_value"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Order items missing required columns")
        for item in reader:
            order_id, seller_id = item["order_id"], item["seller_id"]
            if not order_id or not seller_id:
                raise ValueError("Missing order or seller ID")
            price = nonnegative_number(item["price"], "price")
            freight = nonnegative_number(item["freight_value"], "freight_value")
            if order_id not in aggregates:
                aggregates[order_id] = [0, 0.0, 0.0, set()]
            a = aggregates[order_id]
            a[0] += 1
            a[1] += price
            a[2] += freight
            a[3].add(seller_id)
    return {key: (v[0], round(v[1], 2), round(v[2], 2), len(v[3]))
            for key, v in aggregates.items()}


def load_comparison_cases(folder):
    base, eligibility = load_cases(folder)
    cart = aggregate_items(folder)
    outcomes = {}
    with (Path(folder) / "olist_orders_dataset.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        reader = csv.DictReader(stream)
        if not {"order_id", "order_delivered_customer_date"}.issubset(
            reader.fieldnames or []
        ):
            raise ValueError("Orders missing delivery fields")
        for order in reader:
            outcomes[order["order_id"]] = parse_date(
                order["order_delivered_customer_date"]
            )
    cases = []
    for purchase, order_id, features, late in base:
        if order_id not in cart:
            raise ValueError("Eligible delivery has no item rows")
        delivered = outcomes.get(order_id)
        if delivered is None:
            raise ValueError("Eligible delivery missing delivery outcome")
        item_count, price, freight, seller_count = cart[order_id]
        # Log-scale positive totals to limit the effect of extreme orders.
        expanded = features + (np.log1p(item_count), np.log1p(price),
                               np.log1p(freight), np.log1p(seller_count))
        cases.append((purchase, delivered, expanded, late))
    return cases, eligibility


def models():
    baseline = Pipeline([
        ("encode", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"),
             list(range(len(FEATURES))))
        ])),
        ("model", LogisticRegression(max_iter=500)),
    ])
    expanded = Pipeline([
        ("encode", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"),
             list(range(len(FEATURES)))),
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), list(range(len(FEATURES), len(FEATURES) + len(CART_FEATURES)))),
        ])),
        ("model", LogisticRegression(max_iter=500)),
    ])
    return {
        "constant": DummyClassifier(strategy="prior"),
        "purchase_time_location": baseline,
        "purchase_time_plus_cart_provisional": expanded,
    }


def run(folder, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    cases, eligibility = load_comparison_cases(folder)
    x = np.asarray([case[2] for case in cases], dtype=object)
    y = np.asarray([case[3] for case in cases], dtype=int)
    folds = []
    for month in months:
        if month >= "2018-06":
            raise ValueError("Previously examined test dates cannot be used for model selection")
        train, valid = fold_indices(cases, month, gap_days)
        if min(len(train), len(valid)) < 100 or len(np.unique(y[train])) != 2 or len(np.unique(y[valid])) != 2:
            raise ValueError(f"{month} has insufficient rows or labels")
        outcome = {}
        for name, estimator in models().items():
            # Fit preprocessing separately inside each historical training fold.
            estimator.fit(x[train], y[train])
            outcome[name] = evaluate(y[valid], estimator.predict_proba(x[valid])[:, 1])
        folds.append({
            "validation_month": month, "train_rows": len(train),
            "validation_rows": len(valid), "models": outcome,
        })
    means = {
        name: {
            metric: round(float(np.mean([f["models"][name][metric] for f in folds])), 6)
            for metric in ("average_precision", "roc_auc", "brier_score")
        }
        for name in models()
    }
    return {
        "status": "OLIST_PROVISIONAL_CART_FEATURE_COMPARISON",
        "scope": "Historical completed deliveries, development folds only",
        "months": list(months), "gap_days": gap_days,
        "baseline_features": list(FEATURES),
        "additional_features": list(CART_FEATURES),
        "cart_transforms": "log1p of count, price, freight, unique sellers",
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds, "unweighted_fold_mean": means,
        "limitations": [
            "Final-cart, price, freight and seller values come from retrospective exports; precise purchase-time availability is unverified.",
            "This is an exploratory proxy-feature experiment, not deployment approval.",
            "June-August 2018 already examined and deliberately excluded.",
            "Only delivered orders; labels depend on later outcomes.",
            "Fixed historical folds with 45-day purchase gap and outcome maturity guard.",
            "No threshold tuning, model saving or API serving.",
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
        result = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Olist cart comparison refused: {exc}\n")


if __name__ == "__main__":
    main()
