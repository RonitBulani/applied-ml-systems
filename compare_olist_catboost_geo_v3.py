"""Olist geographic development benchmark: logistic vs native-categorical CatBoost.

All training windows are expanding with 45d purchase gap and outcome maturity
before validation month. No June-August 2018 outcomes, model files, MLflow writes,
threshold tuning or automatic promotion. Purchase-time provenance remains unverified.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from evaluate_olist_geo_ablation_v3 import estimator as logistic_model, feature_columns
from evaluate_olist_rolling_origin_v3 import MONTHS, indices
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_windows import evaluate
from olist_geo_model_features_v3 import GEO_FIRST_COLUMN, GEO_NAMES, load_geo_cases

VARIANTS = ("plus_distance", "plus_seller_distance_interaction")
SEED = 42
CATBOOST_PARAMETERS = {
    "iterations": 350, "depth": 5, "learning_rate": 0.05,
    "l2_leaf_reg": 5, "loss_function": "Logloss", "random_seed": SEED,
    "verbose": False, "allow_writing_files": False, "thread_count": 4,
}


def build_native_frame(x, variant):
    """Choose identical source columns as logistic; keep native categorical types.

    Numeric missing values are NaN: CatBoost learns their handling from the fold.
    This operation never looks at outcome labels or future data statistics.
    """
    cats, nums = feature_columns(variant)
    columns = {}
    for i in cats:
        columns[f"categorical_{i}"] = ["UNKNOWN" if v is None or str(v).strip() == "" else str(v)
                                     for v in x[:, i]]
    for i in nums:
        values = np.asarray(x[:, i], dtype=float)
        if np.isinf(values).any():
            raise ValueError(f"Nonfinite infinite feature in column {i}")
        columns[f"numeric_{i}"] = values
    frame = pd.DataFrame(columns)
    return frame, [f"categorical_{i}" for i in cats]


def catboost_model():
    try:
        from catboost import CatBoostClassifier
    except ImportError as exc:
        raise RuntimeError("CatBoost is not installed: python -m pip install catboost") from exc
    return CatBoostClassifier(**CATBOOST_PARAMETERS)


def score(y, p):
    p = np.asarray(p, dtype=float)
    if len(y) != len(p) or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predictions")
    return {
        "metrics": evaluate(y, p),
        "ece_10_bins": calibration(y, p)["expected_calibration_error_10_bins"],
        "top10_recall": top_budget(y, p, 0.10)["recall"],
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 6),
    }


def summarize(folds):
    metrics = ("roc_auc", "average_precision", "brier_score", "ece_10_bins", "top10_recall", "log_loss")
    result = {}
    for variant in VARIANTS:
        result[variant] = {}
        for algo in ("logistic", "catboost"):
            records = [f["models"][variant][algo] for f in folds]
            result[variant][algo] = {
                key: round(float(np.mean([r["metrics"][key] if key in metrics[:3] else r[key]
                                          for r in records])), 6)
                for key in metrics
            }
    return result


def run(data_dir):
    cases, eligibility, coverage = load_geo_cases(data_dir)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    if x.ndim != 2 or x.shape[1] != GEO_FIRST_COLUMN + len(GEO_NAMES):
        raise ValueError("Unexpected geographic feature schema")
    folds = []
    for month in MONTHS:
        train, valid, start, purchase_cutoff, lower = indices(cases, month, "expanding")
        if min(len(train), len(valid)) < 100 or set(y[train]) != {0, 1} or set(y[valid]) != {0, 1}:
            raise ValueError("Insufficient observations/classes in " + month)
        if any(cases[i][0] >= purchase_cutoff or cases[i][1] >= start for i in train):
            raise ValueError("Training timestamp or outcome maturity violation")
        scored = {}
        for variant in VARIANTS:
            lr = logistic_model(variant)
            lr.fit(x[train], y[train])
            lr_p = lr.predict_proba(x[valid])[:, 1]
            train_frame, categories = build_native_frame(x[train], variant)
            valid_frame, categories_valid = build_native_frame(x[valid], variant)
            if categories != categories_valid or list(train_frame.columns) != list(valid_frame.columns):
                raise ValueError("Training/validation feature schema mismatch")
            cb = catboost_model()
            cb.fit(train_frame, y[train], cat_features=categories)
            cb_p = cb.predict_proba(valid_frame)[:, 1]
            scored[variant] = {"logistic": score(y[valid], lr_p),
                               "catboost": score(y[valid], cb_p)}
        folds.append({"month": month, "train_rows": len(train),
                      "validation_rows": len(valid), "validation_late": int(y[valid].sum()),
                      "models": scored})
    means = summarize(folds)
    deltas = {variant: {k: round(means[variant]["catboost"][k] - means[variant]["logistic"][k], 6)
                        for k in means[variant]["logistic"]} for variant in VARIANTS}
    return {
        "status": "OLIST_V3_GEO_CATBOOST_DEVELOPMENT_COMPARISON",
        "months": list(MONTHS), "history": "expanding", "gap_days": 45,
        "variants": list(VARIANTS), "algorithms": ["logistic", "catboost"],
        "native_catboost_parameters": CATBOOST_PARAMETERS,
        "eligibility": dict(sorted(eligibility.items())), "geographic_coverage": coverage,
        "unweighted_month_mean": means, "catboost_delta_vs_same_feature_logistic": deltas,
        "folds": folds,
        "limitations": [
            "Nine previously explored development months only; not an independent final test.",
            "Both algorithms receive exactly the same source fields, but encoding differs by design.",
            "CatBoost settings were specified before this comparison; no validation-fold early stopping.",
            "Delivery eligibility, seller assignment, cart, promise and ZIP centroids are retrospective proxies.",
            "Labels are restricted to retrospectively delivered orders, with selection bias.",
            "Geographic coordinates are approximate ZIP-prefix proxies, not actual shipping routes.",
            "Monthly calibration remains a concern; do not promote customer-facing probabilities.",
            "No June-August 2018 tuning; no model binary or MLflow writes.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    try:
        if a.output.exists():
            raise ValueError("Refusing to overwrite existing report")
        result = run(a.data_dir)
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
        print(json.dumps({"status": result["status"],
                          "unweighted_month_mean": result["unweighted_month_mean"],
                          "catboost_delta_vs_same_feature_logistic": result["catboost_delta_vs_same_feature_logistic"],
                          "output": str(a.output)}, indent=2))
    except (RuntimeError, ValueError, OSError, TypeError, KeyError) as exc:
        p.exit(1, "Olist CatBoost comparison refused: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
