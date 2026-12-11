"""Compare fixed logistic and nonlinear Olist models on development folds only.

Cart inputs are retrospective proxies with unverified purchase-time provenance.
No tuning on June-August 2018, no saved models, no deployment claims.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from ablate_olist_cart_features import make_model
from compare_olist_cart_features import CART_FEATURES, load_comparison_cases
from evaluate_olist_windows import FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices

MODEL_NAMES = (
    "constant",
    "purchase_time_location",
    "plus_all_cart",
    "cart_hist_gradient_boosting",
)
METRICS = ("average_precision", "roc_auc", "brier_score")


def nonlinear_model():
    """Fixed model; one-hot baseline and categorical-aware boosting are comparable."""
    # Training categorical encoder is fitted independently inside each fold.
    categorical_positions = list(range(len(FEATURES)))
    numeric_positions = list(range(len(FEATURES), len(FEATURES) + len(CART_FEATURES)))
    return Pipeline([
        ("prepare", ColumnTransformer([
            ("categorical", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             categorical_positions),
            ("cart_numeric", "passthrough", numeric_positions),
        ])),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=120, max_leaf_nodes=15,
            min_samples_leaf=75, l2_regularization=1.0,
            categorical_features=categorical_positions,
            early_stopping=False, random_state=42,
        )),
    ])


def build_model(name):
    if name == "cart_hist_gradient_boosting":
        return nonlinear_model()
    if name in ("constant", "purchase_time_location", "plus_all_cart"):
        return make_model(name)
    raise ValueError("Unknown model name: " + str(name))


def run(folder, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if not months or tuple(months) != tuple(sorted(set(months))):
        raise ValueError("Validation months must be unique and in increasing order")
    if any(month >= "2018-06" for month in months):
        raise ValueError("Previously examined final period excluded from model comparison")
    if gap_days < 0:
        raise ValueError("Training gap cannot be negative")

    cases, eligibility = load_comparison_cases(folder)
    x = np.asarray([case[2] for case in cases], dtype=object)
    y = np.asarray([case[3] for case in cases], dtype=int)
    folds = []
    for month in months:
        train, validation = fold_indices(cases, month, gap_days)
        if min(len(train), len(validation)) < 100:
            raise ValueError(f"Insufficient observations in {month}")
        if len(np.unique(y[train])) != 2 or len(np.unique(y[validation])) != 2:
            raise ValueError(f"Both outcomes required in {month}")
        fold_metrics = {}
        for name in MODEL_NAMES:
            model = build_model(name)
            model.fit(x[train], y[train])
            probability = model.predict_proba(x[validation])[:, 1]
            fold_metrics[name] = evaluate(y[validation], probability)
        folds.append({
            "validation_month": month,
            "training_rows": len(train),
            "validation_rows": len(validation),
            "models": fold_metrics,
        })
    means = {
        name: {
            metric: round(float(np.mean([f["models"][name][metric] for f in folds])), 6)
            for metric in METRICS
        }
        for name in MODEL_NAMES
    }
    difference_from_logistic = {
        metric: round(means["cart_hist_gradient_boosting"][metric] -
                      means["plus_all_cart"][metric], 6)
        for metric in METRICS
    }
    return {
        "status": "OLIST_FIXED_NONLINEAR_DEVELOPMENT_COMPARISON",
        "feature_scope": "purchase-time/location features plus provisional retrospective cart values",
        "features": list(FEATURES) + list(CART_FEATURES),
        "nonlinear_configuration": {
            "algorithm": "HistGradientBoostingClassifier",
            "learning_rate": 0.05, "max_iter": 120, "max_leaf_nodes": 15,
            "min_samples_leaf": 75, "l2_regularization": 1.0, "random_state": 42,
            "early_stopping": False,
        },
        "validation_months": list(months),
        "purchase_gap_days": gap_days,
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds,
        "unweighted_fold_mean": means,
        "nonlinear_minus_expanded_logistic": difference_from_logistic,
        "notes": [
            "These are fixed illustrative model specifications, not hyperparameter optimisation.",
            "Training-only transformations are fitted separately for every historical fold.",
            "Purchase-time availability of retrospective cart values is unverified.",
            "The original June-August 2018 period was already examined and is not used here.",
            "Training contains only completed deliveries with labels available by the fold start.",
            "No model artifacts, threshold optimisation or MLflow runs created.",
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
        parser.exit(1, f"Olist nonlinear comparison refused: {exc}\n")


if __name__ == "__main__":
    main()
