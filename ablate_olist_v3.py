"""Read-only Olist v3 feature-group ablation on five fixed development folds.

Compares a reproduced existing cart+promise logistic reference against seller-state
relationship features, product attributes, and both together. Fits preprocessing
within each training fold. Never uses June-August 2018 to select a model, writes
model binaries, or modifies MLflow. All added features are retrospective proxies
with unverified purchase-time availability.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from compare_olist_promise_features import make_model
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_windows import FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices, fold_boundaries
from olist_v3_features import BASE_COUNT, NEW_CATEGORICAL, NEW_NUMERIC, load_cases

BASE_CATEGORICAL = tuple(range(len(FEATURES)))
BASE_NUMERIC = tuple(range(len(FEATURES), BASE_COUNT))
GEO_COLUMN = BASE_COUNT  # seller_relation
PRODUCT_CATEGORY_COLUMN = BASE_COUNT + 1
PRODUCT_NUMERIC = tuple(range(BASE_COUNT + len(NEW_CATEGORICAL),
                              BASE_COUNT + len(NEW_CATEGORICAL) + len(NEW_NUMERIC)))
VARIANTS = (
    "existing_cart_promise_logistic",
    "plus_seller_relation",
    "plus_product_features",
    "plus_seller_and_product",
)


def included_columns(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown feature variant: " + str(variant))
    if variant == "existing_cart_promise_logistic":
        return BASE_CATEGORICAL, BASE_NUMERIC
    cats = list(BASE_CATEGORICAL)
    nums = list(BASE_NUMERIC)
    if variant in ("plus_seller_relation", "plus_seller_and_product"):
        cats.append(GEO_COLUMN)
    if variant in ("plus_product_features", "plus_seller_and_product"):
        cats.append(PRODUCT_CATEGORY_COLUMN)
        nums.extend(PRODUCT_NUMERIC)
    return tuple(cats), tuple(nums)


def build_model(variant):
    cats, nums = included_columns(variant)
    if variant == "existing_cart_promise_logistic":
        return make_model("purchase_time_cart_promise_provisional")
    return Pipeline([
        ("features", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), list(cats)),
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]), list(nums)),
        ])),
        ("classifier", LogisticRegression(max_iter=500)),
    ])


def run(data_dir, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if tuple(months) != VALIDATION_MONTHS or gap_days != PURCHASE_GAP_DAYS:
        raise ValueError("Only existing five development folds and 45-day gap allowed")
    cases, eligibility = load_cases(data_dir)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    expected_columns = BASE_COUNT + len(NEW_CATEGORICAL) + len(NEW_NUMERIC)
    if x.ndim != 2 or x.shape[1] != expected_columns:
        raise ValueError("Unexpected Olist v3 feature schema")
    folds = []
    for month in months:
        train, valid = fold_indices(cases, month, gap_days)
        start, _, purchase_cutoff = fold_boundaries(month, gap_days)
        if min(len(train), len(valid)) < 100 or set(y[train]) != {0, 1} or set(y[valid]) != {0, 1}:
            raise ValueError("Insufficient cases or both labels in " + month)
        if any(cases[i][1] >= start or cases[i][0] >= purchase_cutoff for i in train):
            raise ValueError("Training cutoff / outcome maturity violated in " + month)
        results = {}
        for variant in VARIANTS:
            estimator = build_model(variant)
            estimator.fit(x[train], y[train])
            p = estimator.predict_proba(x[valid])[:, 1]
            results[variant] = {
                "metrics": evaluate(y[valid], p),
                "expected_calibration_error_10_bins": calibration(y[valid], p)["expected_calibration_error_10_bins"],
                "top_10_percent": {k: v for k, v in top_budget(y[valid], p, 0.10).items()
                                   if k in ("selected_rows", "late_in_selected", "precision", "recall", "lift_vs_prevalence")},
            }
        folds.append({"month": month, "train_rows": len(train), "validation_rows": len(valid), "models": results})
    metrics = ("roc_auc", "average_precision", "brier_score")
    summaries = {}
    for variant in VARIANTS:
        summary = {metric: round(float(np.mean([f["models"][variant]["metrics"][metric] for f in folds])), 6)
                   for metric in metrics}
        summary["expected_calibration_error_10_bins"] = round(float(np.mean([
            f["models"][variant]["expected_calibration_error_10_bins"] for f in folds])), 6)
        summary["top10_recall"] = round(float(np.mean([
            f["models"][variant]["top_10_percent"]["recall"] for f in folds])), 6)
        summaries[variant] = summary
    baseline = summaries[VARIANTS[0]]
    deltas = {v: {metric: round(summaries[v][metric] - baseline[metric], 6)
                  for metric in summaries[v]} for v in VARIANTS[1:]}
    return {
        "status": "OLIST_V3_FEATURE_GROUP_ABLATION",
        "scope": "Fixed previously examined development folds; retrospective delivered-only population",
        "validation_months": list(months), "purchase_gap_days": gap_days,
        "features": {
            variant: {"categorical_indices": list(included_columns(variant)[0]),
                      "numeric_indices": list(included_columns(variant)[1])}
            for variant in VARIANTS},
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds, "unweighted_fold_mean": summaries,
        "delta_vs_reference": deltas,
        "limitations": [
            "Development ablation only; folds share training histories and are not independent final confirmation.",
            "No June-August 2018 outcomes used; these previously examined months are not an untouched holdout.",
            "Seller assignment, product catalogue, cart and promise are retrospective proxies, not verified checkout-time snapshots.",
            "Calibration errors and delivered-only selection bias preclude customer-facing probabilities.",
            "No model files, MLflow modifications, threshold tuning or automatic promotion.",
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
        with args.output.open("x", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
            fh.write("\n")
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, "Olist ablation refused: " + str(exc) + "\n")

if __name__ == "__main__":
    main()
