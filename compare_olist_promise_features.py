"""Explore checkout delivery promise as a provisional Olist predictor.

Olist's data dictionary describes the estimated date as given at purchase;
its immutability in this retrospective export is not independently verified.
Compares fixed logistic models on five development folds only. The previously
examined June-August 2018 period is not fitted, scored, or used for selection.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from audit_olist import parse_date
from compare_olist_cart_features import CART_FEATURES, aggregate_items
from evaluate_olist_windows import FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices
from train_olist_baseline import load_cases as load_cases_original

PROMISE_INDEX = len(FEATURES) + len(CART_FEATURES)
VARIANTS = {
    "constant": (),
    "purchase_time_location": (),
    "purchase_time_plus_promise_provisional": (PROMISE_INDEX,),
    "purchase_time_plus_cart_provisional": tuple(range(len(FEATURES), PROMISE_INDEX)),
    "purchase_time_cart_promise_provisional": tuple(range(len(FEATURES), PROMISE_INDEX + 1)),
}
METRICS = ("average_precision", "roc_auc", "brier_score")


def promise_days(purchase, estimated):
    if estimated is None:
        raise ValueError("Estimated delivery date required for eligible order")
    duration = (estimated.date() - purchase.date()).days
    if duration < 0:
        raise ValueError("Estimated delivery precedes purchase date")
    return duration


def load_cases(folder):
    base, eligibility = load_cases_original(folder)
    carts = aggregate_items(folder)
    dates = {}
    with (Path(folder) / "olist_orders_dataset.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"order_id", "order_delivered_customer_date", "order_estimated_delivery_date"}.issubset(reader.fieldnames or []):
            raise ValueError("Orders missing delivery date fields")
        for order in reader:
            key = order["order_id"]
            if not key or key in dates:
                raise ValueError("Duplicate or missing order ID")
            dates[key] = (
                parse_date(order["order_delivered_customer_date"]),
                parse_date(order["order_estimated_delivery_date"]),
            )

    cases = []
    for purchase, order_id, features, late in base:
        if order_id not in carts or order_id not in dates:
            raise ValueError("Eligible order missing cart or order record")
        delivered, estimated = dates[order_id]
        if delivered is None:
            raise ValueError("Eligible order has no actual delivery")
        count, price, freight, sellers = carts[order_id]
        value = features + (
            float(np.log1p(count)), float(np.log1p(price)),
            float(np.log1p(freight)), float(np.log1p(sellers)),
            float(promise_days(purchase, estimated)),
        )
        cases.append((purchase, delivered, value, late))
    return cases, eligibility



def make_model(name):
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant: {name}")
    if name == "constant":
        return DummyClassifier(strategy="prior")
    positions = VARIANTS[name]
    transformers = [
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(range(len(FEATURES))))
    ]
    if positions:
        transformers.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            list(positions),
        ))
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers)),
        ("model", LogisticRegression(max_iter=500)),
    ])


def run(folder, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if not months or tuple(months) != tuple(sorted(set(months))):
        raise ValueError("Validation months must be unique and chronological")
    if any(month >= "2018-06" for month in months):
        raise ValueError("Do not use previously examined final period")
    if gap_days < 0:
        raise ValueError("Negative purchase gap prohibited")
    cases, eligibility = load_cases(folder)
    x = np.asarray([case[2] for case in cases], dtype=object)
    y = np.asarray([case[3] for case in cases], dtype=int)
    folds = []
    for month in months:
        train, valid = fold_indices(cases, month, gap_days)
        if min(len(train), len(valid)) < 100 or len(np.unique(y[train])) != 2 or len(np.unique(y[valid])) != 2:
            raise ValueError(f"Insufficient training/validation labels for {month}")
        results = {}
        for name in VARIANTS:
            model = make_model(name)
            model.fit(x[train], y[train])
            results[name] = evaluate(y[valid], model.predict_proba(x[valid])[:, 1])
        folds.append({
            "validation_month": month,
            "training_rows": len(train),
            "validation_rows": len(valid),
            "models": results,
        })
    means = {
        name: {
            metric: round(float(np.mean([f["models"][name][metric] for f in folds])), 6)
            for metric in METRICS
        }
        for name in VARIANTS
    }
    return {
        "status": "OLIST_PROVISIONAL_PROMISE_DEVELOPMENT_COMPARISON",
        "purpose": "Assess whether the documented checkout delivery promise adds signal",
        "feature_order": list(FEATURES) + list(CART_FEATURES) + ["promised_calendar_days"],
        "variants": {
            k: ["promised_calendar_days" if i == PROMISE_INDEX else CART_FEATURES[i-len(FEATURES)] for i in v]
            for k, v in VARIANTS.items()
        },
        "validation_months": list(months),
        "purchase_gap_days": gap_days,
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds,
        "unweighted_fold_mean": means,
        "limitations": [
            "Estimated delivery date is described by Olist as communicated at purchase; retrospective immutability is not verified.",
            "Promised duration is derived from the target-defining estimated date; it is a legitimate candidate only when that date is available at prediction time.",
            "Cart features likewise have unverified purchase-time provenance.",
            "Only completed deliveries are labelled; selection bias remains.",
            "Previously examined June-August 2018 period excluded from fitting and scoring.",
            "No threshold tuning, model saving, operational approval or automatic MLflow import.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output exists; refusing overwrite")
        result = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Olist promise comparison refused: {exc}\n")


if __name__ == "__main__":
    main()
