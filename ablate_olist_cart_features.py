"""Ablate provisional Olist cart features on fixed development-time folds.

Retrospective cart values have unverified purchase-time provenance. This is
comparative research only, not a deployable purchase-time inference pipeline.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from compare_olist_cart_features import CART_FEATURES, load_comparison_cases
from evaluate_olist_windows import (
    FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices,
)

VARIANTS = {
    "constant": (),
    "purchase_time_location": (),
    "plus_item_count": ("item_count",),
    "plus_item_price_total": ("item_price_total",),
    "plus_freight_total": ("freight_total",),
    "plus_seller_count": ("seller_count",),
    "plus_all_cart": CART_FEATURES,
}
METRICS = ("average_precision", "roc_auc", "brier_score")


def feature_positions(additions):
    unknown = set(additions) - set(CART_FEATURES)
    if unknown:
        raise ValueError(f"Unknown cart features: {sorted(unknown)}")
    return [len(FEATURES) + CART_FEATURES.index(name) for name in additions]


def make_model(name):
    if name not in VARIANTS:
        raise ValueError(f"Unknown variant: {name}")
    if name == "constant":
        return DummyClassifier(strategy="prior")
    transformers = [
        ("purchase_features", OneHotEncoder(handle_unknown="ignore"),
         list(range(len(FEATURES)))),
    ]
    numeric = feature_positions(VARIANTS[name])
    if numeric:
        transformers.append((
            "cart_features",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))
    return Pipeline([
        ("preprocess", ColumnTransformer(transformers)),
        ("classifier", LogisticRegression(max_iter=500)),
    ])


def run(folder, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if not months or tuple(sorted(set(months))) != tuple(months):
        raise ValueError("Validation months must be nonempty, unique and chronological")
    if any(month >= "2018-06" for month in months):
        raise ValueError("Previously examined June-August 2018 is excluded")
    if gap_days < 0:
        raise ValueError("Training gap must not be negative")
    cases, eligibility = load_comparison_cases(folder)
    x = np.asarray([case[2] for case in cases], dtype=object)
    y = np.asarray([case[3] for case in cases], dtype=int)
    folds = []
    for month in months:
        train, valid = fold_indices(cases, month, gap_days)
        if min(len(train), len(valid)) < 100:
            raise ValueError(f"{month}: insufficient training or validation records")
        if len(np.unique(y[train])) != 2 or len(np.unique(y[valid])) != 2:
            raise ValueError(f"{month}: both labels required in each cohort")
        comparisons = {}
        for name in VARIANTS:
            model = make_model(name)
            # Pipelines fit encoders and scalers using this fold's training rows only.
            model.fit(x[train], y[train])
            scores = model.predict_proba(x[valid])[:, 1]
            comparisons[name] = evaluate(y[valid], scores)
        folds.append({
            "validation_month": month,
            "training_rows": len(train),
            "validation_rows": len(valid),
            "models": comparisons,
        })

    means = {
        name: {
            metric: round(float(np.mean([fold["models"][name][metric] for fold in folds])), 6)
            for metric in METRICS
        }
        for name in VARIANTS
    }
    baseline = means["purchase_time_location"]
    deltas = {
        name: {
            metric: round(means[name][metric] - baseline[metric], 6)
            for metric in METRICS
        }
        for name in VARIANTS if name not in ("constant", "purchase_time_location")
    }
    wins = {
        name: {
            "roc_auc_better": sum(
                f["models"][name]["roc_auc"] > f["models"]["purchase_time_location"]["roc_auc"]
                for f in folds
            ),
            "average_precision_better": sum(
                f["models"][name]["average_precision"] > f["models"]["purchase_time_location"]["average_precision"]
                for f in folds
            ),
            "brier_score_better": sum(
                f["models"][name]["brier_score"] < f["models"]["purchase_time_location"]["brier_score"]
                for f in folds
            ),
        }
        for name in deltas
    }
    return {
        "status": "OLIST_PROVISIONAL_CART_FEATURE_ABLATION",
        "experiment_type": "Retrospective development-fold ablation; no final test",
        "base_features": list(FEATURES),
        "candidate_cart_features": list(CART_FEATURES),
        "feature_transform": "log1p(cart values), then scaling fitted on training fold only",
        "variants": {name: list(features) for name, features in VARIANTS.items()},
        "validation_months": list(months),
        "purchase_gap_days": gap_days,
        "train_eligibility": "Only delivered orders with outcome known before validation starts",
        "dataset_eligibility": dict(sorted(eligibility.items())),
        "folds": folds,
        "unweighted_fold_mean": means,
        "mean_delta_from_purchase_time_location": deltas,
        "fold_win_counts": wins,
        "notes": [
            "Positive delta is better for AP/ROC-AUC; negative delta is better for Brier.",
            "Ablation comparisons are descriptive; overlapping training sets mean folds are dependent.",
            "Cart price, freight, final item count and seller associations have unverified purchase-time availability.",
            "No training or model selection on the previously inspected June-August 2018 test period.",
            "The test cohort is no longer untouched due to prior evaluation.",
            "No model saved, no threshold tuned, no MLflow run created.",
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
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.exit(1, f"Olist ablation refused: {exc}\n")


if __name__ == "__main__":
    main()
