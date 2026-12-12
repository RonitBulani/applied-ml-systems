"""Fixed Olist v3 development experiment: existing cart/promise vs seller/product enrichment.

Research-only; no new MLflow runs, model binaries, API promotion, or post-May-2018
model selection. Fold-local preprocessing; outcome-matured training only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from compare_olist_promise_features import make_model
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_windows import FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices, fold_boundaries
from olist_v3_features import BASE_COUNT, NEW_CATEGORICAL, NEW_NUMERIC, load_cases

N_CATS = len(FEATURES) + len(NEW_CATEGORICAL)
ALL_COLUMNS = list(range(BASE_COUNT + len(NEW_CATEGORICAL) + len(NEW_NUMERIC)))
CAT_COLS = list(range(len(FEATURES))) + list(range(BASE_COUNT, BASE_COUNT + len(NEW_CATEGORICAL)))
NUM_COLS = list(range(len(FEATURES), BASE_COUNT)) + list(range(BASE_COUNT + len(NEW_CATEGORICAL), len(ALL_COLUMNS)))
MODEL_NAMES = ("existing_cart_promise_logistic", "expanded_logistic", "expanded_hist_gradient_boosting")


def model(name):
    if name == "existing_cart_promise_logistic":
        return make_model("purchase_time_cart_promise_provisional")
    if name == "expanded_logistic":
        return Pipeline([
            ("features", ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
                ("numeric", Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]), NUM_COLS),
            ])),
            ("classifier", LogisticRegression(max_iter=500)),
        ])
    if name == "expanded_hist_gradient_boosting":
        return Pipeline([
            ("features", ColumnTransformer([
                ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), CAT_COLS),
                ("numeric", SimpleImputer(strategy="median"), NUM_COLS),
            ])),
            ("classifier", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=150, max_leaf_nodes=15,
                min_samples_leaf=75, l2_regularization=1.0,
                categorical_features=list(range(N_CATS)), early_stopping=False,
                random_state=42,
            )),
        ])
    raise ValueError("Unknown model")


def run(data_dir, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if tuple(months) != VALIDATION_MONTHS or gap_days != PURCHASE_GAP_DAYS:
        raise ValueError("Only fixed five development months and 45-day gap allowed")
    cases, eligibility = load_cases(data_dir)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    folds = []
    for month in months:
        tr, va = fold_indices(cases, month, gap_days)
        if min(len(tr), len(va)) < 100 or set(y[tr]) != {0, 1} or set(y[va]) != {0, 1}:
            raise ValueError("Insufficient labelled cases in " + month)
        start, _, _ = fold_boundaries(month, gap_days)
        if any(cases[i][1] >= start for i in tr):
            raise ValueError("Training outcome maturity violated")
        results = {}
        for name in MODEL_NAMES:
            estimator = model(name)
            estimator.fit(x[tr], y[tr])
            probability = estimator.predict_proba(x[va])[:, 1]
            results[name] = {
                "metrics": evaluate(y[va], probability),
                "calibration": calibration(y[va], probability),
                "top_10_percent": top_budget(y[va], probability, 0.10),
            }
        folds.append({"month": month, "train_rows": len(tr),
                      "validation_rows": len(va), "models": results})
    metric_names = ("average_precision", "roc_auc", "brier_score")
    means = {name: {
        metric: round(float(np.mean([f["models"][name]["metrics"][metric] for f in folds])), 6)
        for metric in metric_names
    } for name in MODEL_NAMES}
    return {
        "status": "OLIST_V3_FIXED_DEVELOPMENT_COMPARISON",
        "population": "Retrospective eligible delivered orders only",
        "feature_scope": "Provisional seller/product, archived cart and promise fields; point-in-time availability unverified",
        "extra_categorical": list(NEW_CATEGORICAL),
        "extra_numeric": list(NEW_NUMERIC),
        "folds_used_for_selection": list(months),
        "purchase_gap_days": gap_days,
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds, "unweighted_fold_mean": means,
        "limitations": [
            "Existing Olist development windows already examined, not independent final confirmation.",
            "June-August 2018 excluded entirely from fitted/scored comparisons.",
            "Training-only preprocessing and maturity guard; no calibration model is fitted.",
            "Seller assignment, product catalogue, final cart and archived promise histories not proven as-of purchase.",
            "No claims of deployable current predictions or trustworthy calibrated probabilities.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Output report already exists; refusing overwrite")
        report = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"Olist v3 comparison refused: {exc}\n")


if __name__ == "__main__":
    main()
