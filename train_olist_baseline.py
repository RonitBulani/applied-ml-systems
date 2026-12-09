"""Chronological, purchase-time-only Olist late-delivery development baseline.

Uses order-purchase timestamp and customer state, excluding any shipment, product,
review or actual-delivery data as features. Labels require retrospective delivery.
No model is saved; this is a validation experiment, not a live prediction service.
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from audit_olist import classify_delivery, parse_date

FEATURES = ("customer_state", "purchase_month", "purchase_weekday", "purchase_hour")


def load_cases(folder):
    folder = Path(folder)
    customers = {}
    with (folder / "olist_customers_dataset.csv").open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = row["customer_id"]
            if not key or key in customers:
                raise ValueError("Duplicate or missing customer ID")
            customers[key] = (row.get("customer_state") or "UNKNOWN").strip() or "UNKNOWN"
    cases, seen = [], set()
    rejection = Counter()
    with (folder / "olist_orders_dataset.csv").open(newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            key = row["order_id"]
            if not key or key in seen:
                raise ValueError("Duplicate or missing order ID")
            seen.add(key)
            reason, late = classify_delivery(row)
            rejection[reason] += 1
            if reason != "eligible":
                continue
            customer_id = row["customer_id"]
            if customer_id not in customers:
                raise ValueError("Order references missing customer")
            date = parse_date(row["order_purchase_timestamp"])
            cases.append((date, key, (
                customers[customer_id], str(date.month), str(date.weekday()), str(date.hour)
            ), int(late)))
    cases.sort(key=lambda x: (x[0], x[1]))
    if len(cases) < 100 or len(set(x[3] for x in cases)) < 2:
        raise ValueError("Not enough eligible orders and labels")
    return cases, rejection


def split_indices(cases):
    """70/15/15 chronological split; never split identical purchase timestamps."""
    n = len(cases)
    boundaries = []
    for ratio in (0.7, 0.85):
        index = int(n * ratio)
        while index < n and cases[index - 1][0] == cases[index][0]:
            index += 1
        boundaries.append(index)
    a, b = boundaries
    if not 0 < a < b < n:
        raise ValueError("Unable to create three time-separated cohorts")
    return np.arange(0, a), np.arange(a, b), np.arange(b, n)


def score(y, probabilities, threshold):
    labels = probabilities >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, labels, average="binary", zero_division=0
    )
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, labels, labels=[0, 1]).ravel())
    return {
        "n": int(len(y)), "late": int(y.sum()), "late_rate": round(float(y.mean()), 6),
        "average_precision": round(float(average_precision_score(y, probabilities)), 6),
        "roc_auc": round(float(roc_auc_score(y, probabilities)), 6),
        "brier_score": round(float(brier_score_loss(y, probabilities)), 6),
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision), 6), "recall": round(float(recall), 6),
        "f1": round(float(f1), 6), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def train(folder):
    cases, reasons = load_cases(folder)
    train_ix, valid_ix, test_ix = split_indices(cases)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    for name, ix in (("train", train_ix), ("validation", valid_ix), ("test", test_ix)):
        if len(ix) < 100 or len(np.unique(y[ix])) < 2:
            raise ValueError(f"{name} lacks enough cases or both labels")
    specs = {
        "constant": DummyClassifier(strategy="prior"),
        "purchase_time_location": Pipeline([
            ("encode", ColumnTransformer([("categorical", OneHotEncoder(handle_unknown="ignore"), list(range(len(FEATURES))))])),
            ("model", LogisticRegression(max_iter=500)),
        ]),
    }
    fitted, validation = {}, {}
    for name, model in specs.items():
        model.fit(x[train_ix], y[train_ix])
        probs = model.predict_proba(x[valid_ix])[:, 1]
        threshold = 0.5 if name == "constant" else max(
            (float(t) for t in np.arange(0.05, 0.951, 0.05)),
            key=lambda t: (score(y[valid_ix], probs, t)["f1"], -abs(t - 0.5))
        )
        fitted[name] = (model, threshold)
        validation[name] = score(y[valid_ix], probs, threshold)
    # This report performs one illustrative test evaluation after selection.
    chosen = max(specs, key=lambda name: validation[name]["average_precision"])
    selected_model, threshold = fitted[chosen]
    test_probs = selected_model.predict_proba(x[test_ix])[:, 1]
    def cohort(ix):
        return {
            "rows": int(len(ix)), "late": int(y[ix].sum()),
            "first_purchase": cases[int(ix[0])][0].isoformat(),
            "last_purchase": cases[int(ix[-1])][0].isoformat(),
        }
    return {
        "status": "OLIST_PURCHASE_TIME_DEVELOPMENT_BASELINE",
        "target": "actual delivery calendar date after estimated delivery calendar date",
        "scope": "delivered orders only, retrospectively labelled",
        "feature_order": list(FEATURES),
        "features_excluded": "actual delivery, shipment, reviews, products, items, payments and estimated delivery promise",
        "eligible_cases": len(cases),
        "target_eligibility": dict(sorted(reasons.items())),
        "split_policy": "70/15/15 by purchase timestamp, ties kept in one cohort",
        "train": cohort(train_ix), "validation": cohort(valid_ix), "test": cohort(test_ix),
        "validation_models": validation,
        "selected_model": chosen,
        "test_selected_model": score(y[test_ix], test_probs, threshold),
        "limitations": [
            "Only delivered orders are included, causing selection bias.",
            "No proof that customer state and timestamp snapshot reflect the precise purchase-time state.",
            "Data is historical (2016-2018), not evidence of current operational performance.",
            "The test period is evaluated in this run and should not be described as untouched afterward.",
            "No model artifact or production service is created.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output report already exists; refusing overwrite")
        result = train(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        p.exit(1, f"Olist baseline refused: {exc}\n")


if __name__ == "__main__":
    main()
