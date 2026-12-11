"""Olist expanding-window validation with an outcome-maturity guard.

Five development validation months; deliberately excludes June-August 2018.
No saved model or threshold tuning. Labels are retrospective delivered orders.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from audit_olist import classify_delivery, parse_date

VALIDATION_MONTHS = ("2017-09", "2017-11", "2018-01", "2018-03", "2018-05")
PURCHASE_GAP_DAYS = 45
FEATURES = ("customer_state", "purchase_month", "purchase_weekday", "purchase_hour")


def read_cases(folder):
    folder = Path(folder)
    customers = {}
    with (folder / "olist_customers_dataset.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"customer_id", "customer_state"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing customer columns")
        for row in reader:
            key = row["customer_id"]
            if not key or key in customers:
                raise ValueError("Duplicate or missing customer ID")
            customers[key] = (row.get("customer_state") or "UNKNOWN").strip() or "UNKNOWN"
    cases, identifiers = [], set()
    eligibility = Counter()
    with (folder / "olist_orders_dataset.csv").open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"order_id", "customer_id", "order_status", "order_purchase_timestamp",
                    "order_delivered_customer_date", "order_estimated_delivery_date"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing order columns")
        for row in reader:
            key = row["order_id"]
            if not key or key in identifiers:
                raise ValueError("Duplicate or missing order ID")
            identifiers.add(key)
            reason, late = classify_delivery(row)
            eligibility[reason] += 1
            if reason != "eligible":
                continue
            if row["customer_id"] not in customers:
                raise ValueError("Missing customer for eligible order")
            purchase = parse_date(row["order_purchase_timestamp"])
            delivered = parse_date(row["order_delivered_customer_date"])
            features = (customers[row["customer_id"]], str(purchase.month),
                        str(purchase.weekday()), str(purchase.hour))
            cases.append((purchase, delivered, features, int(late)))
    cases.sort(key=lambda x: x[0])
    return cases, eligibility


def fold_boundaries(month, gap_days=PURCHASE_GAP_DAYS):
    start = datetime.strptime(month, "%Y-%m")
    end = datetime(start.year + (start.month == 12), (start.month % 12) + 1, 1)
    return start, end, start - timedelta(days=gap_days)


def fold_indices(cases, month, gap_days=PURCHASE_GAP_DAYS):
    start, end, latest_purchase = fold_boundaries(month, gap_days)
    # Require outcomes known when the fold's training model would be fitted.
    train = [i for i, (purchase, delivered, _, _) in enumerate(cases)
             if purchase < latest_purchase and delivered < start]
    validation = [i for i, (purchase, _, _, _) in enumerate(cases)
                  if start <= purchase < end]
    return train, validation


def evaluate(y, predictions):
    return {
        "orders": int(len(y)), "late": int(y.sum()),
        "late_rate": round(float(y.mean()), 6),
        "average_precision": round(float(average_precision_score(y, predictions)), 6),
        "roc_auc": round(float(roc_auc_score(y, predictions)), 6),
        "brier_score": round(float(brier_score_loss(y, predictions)), 6),
    }


def run(folder, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    cases, eligibility = read_cases(folder)
    if not cases:
        raise ValueError("No eligible deliveries")
    x = np.asarray([case[2] for case in cases], dtype=object)
    y = np.asarray([case[3] for case in cases], dtype=int)
    folds = []
    for month in months:
        if month >= "2018-06":
            raise ValueError("Do not use already examined June-August 2018 period")
        start, end, latest_purchase = fold_boundaries(month, gap_days)
        train, valid = fold_indices(cases, month, gap_days)
        if min(len(train), len(valid)) < 100 or len(set(y[train])) < 2 or len(set(y[valid])) < 2:
            raise ValueError(f"Insufficient cases or both labels in {month}")
        models = {
            "constant": DummyClassifier(strategy="prior"),
            "purchase_time_location": Pipeline([
                ("encode", ColumnTransformer([
                    ("categorical", OneHotEncoder(handle_unknown="ignore"),
                     list(range(len(FEATURES))))
                ])),
                ("model", LogisticRegression(max_iter=500)),
            ]),
        }
        results = {}
        for name, model in models.items():
            model.fit(x[train], y[train])
            results[name] = evaluate(y[valid], model.predict_proba(x[valid])[:, 1])
        folds.append({
            "validation_month": month,
            "train_rows": len(train), "train_late": int(y[train].sum()),
            "latest_allowed_training_purchase_exclusive": latest_purchase.isoformat(),
            "training_outcomes_known_before": start.isoformat(),
            "validation_rows": len(valid),
            "validation_window": [start.isoformat(), end.isoformat()],
            "models": results,
        })
    summary = {
        name: {
            metric: round(float(np.mean([fold["models"][name][metric] for fold in folds])), 6)
            for metric in ("average_precision", "roc_auc", "brier_score")
        }
        for name in ("constant", "purchase_time_location")
    }
    return {
        "status": "OLIST_EXPANDING_WINDOW_DEVELOPMENT_VALIDATION",
        "purpose": "Assess temporal stability of purchase-time/location baseline",
        "feature_order": list(FEATURES),
        "months": list(months), "gap_days": gap_days,
        "maturity_policy": "Purchase precedes validation by the gap and delivery outcome is known before validation starts",
        "training_scope": "Retrospective delivered orders; validation outcomes can mature afterward",
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds, "unweighted_fold_mean": summary,
        "limitations": [
            "June-August 2018 was already examined and is excluded.",
            "Expanding training cohorts overlap; folds are not independent.",
            "Completed-delivery selection and feature provenance limitations remain.",
            "A 45-day gap is a design choice, not a guarantee of fully matured outcomes.",
            "No decision threshold is tuned or classification F1 reported.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite existing report")
        result = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, csv.Error) as exc:
        parser.exit(1, f"Olist windows evaluation refused: {exc}\n")


if __name__ == "__main__":
    main()
