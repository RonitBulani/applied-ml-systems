"""Read-only predeclared CatBoost complexity sensitivity on Olist development months.

Uses same full-feature inputs, expanding folds, 45d gap and maturity guard as
compare_olist_catboost_geo_v3. Fixed configs only. No held-out June-August,
MLflow writes, model persistence, threshold selection or early stopping.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_olist_catboost_geo_v3 import build_native_frame, score, CATBOOST_PARAMETERS
from evaluate_olist_rolling_origin_v3 import MONTHS, indices
from olist_geo_model_features_v3 import GEO_FIRST_COLUMN, GEO_NAMES, load_geo_cases

VARIANT = "plus_seller_distance_interaction"
CONFIGS = {
    "depth2_150": {"depth": 2, "iterations": 150, "learning_rate": 0.03, "l2_leaf_reg": 5},
    "depth3_250": {"depth": 3, "iterations": 250, "learning_rate": 0.03, "l2_leaf_reg": 5},
    "depth4_250": {"depth": 4, "iterations": 250, "learning_rate": 0.03, "l2_leaf_reg": 10},
}
METRICS = ("roc_auc", "average_precision", "brier_score", "ece_10_bins", "top10_recall", "log_loss")


def parameters(name):
    if name not in CONFIGS:
        raise ValueError("Unapproved CatBoost configuration")
    result = dict(CATBOOST_PARAMETERS)
    result.update(CONFIGS[name])
    return result


def mean_metrics(records):
    if not records:
        raise ValueError("Missing fold records")
    return {k: round(float(np.mean([
        rec["metrics"][k] if k in ("roc_auc", "average_precision", "brier_score") else rec[k]
        for rec in records])), 6) for k in METRICS}


def reference_from_report(path):
    """Optional comparison to the already-run reference, without refitting it."""
    if path is None:
        return None
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if (report.get("status") != "OLIST_V3_GEO_CATBOOST_DEVELOPMENT_COMPARISON"
            or tuple(report.get("months", [])) != MONTHS
            or report.get("history") != "expanding" or report.get("gap_days") != 45
            or report.get("native_catboost_parameters") != CATBOOST_PARAMETERS):
        raise ValueError("Previous reference report is incompatible")
    folds = report.get("folds", [])
    if len(folds) != len(MONTHS) or tuple(f.get("month") for f in folds) != MONTHS:
        raise ValueError("Previous reference folds are incompatible")
    return {
        "logistic": mean_metrics([f["models"][VARIANT]["logistic"] for f in folds]),
        "catboost_depth5_350": mean_metrics([f["models"][VARIANT]["catboost"] for f in folds]),
    }


def run(folder, previous_report=None):
    from catboost import CatBoostClassifier
    cases, eligibility, coverage = load_geo_cases(folder)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    if x.ndim != 2 or x.shape[1] != GEO_FIRST_COLUMN + len(GEO_NAMES):
        raise ValueError("Unexpected geographic feature schema")
    folds = []
    for month in MONTHS:
        train, valid, start, purchase_cutoff, _ = indices(cases, month, "expanding")
        if min(len(train), len(valid)) < 100 or set(y[train]) != {0, 1} or set(y[valid]) != {0, 1}:
            raise ValueError("Insufficient train/validation classes in " + month)
        if any(cases[i][0] >= purchase_cutoff or cases[i][1] >= start for i in train):
            raise ValueError("Training purchase or outcome maturity breach")
        tr_frame, cats = build_native_frame(x[train], VARIANT)
        va_frame, cats_va = build_native_frame(x[valid], VARIANT)
        if cats != cats_va or list(tr_frame.columns) != list(va_frame.columns):
            raise ValueError("Categorical/frame mismatch")
        metrics = {}
        for name in CONFIGS:
            model = CatBoostClassifier(**parameters(name))
            model.fit(tr_frame, y[train], cat_features=cats)
            metrics[name] = score(y[valid], model.predict_proba(va_frame)[:, 1])
        folds.append({"month": month, "train_rows": len(train), "validation_rows": len(valid),
                      "validation_late": int(y[valid].sum()), "models": metrics})
    means = {name: mean_metrics([f["models"][name] for f in folds]) for name in CONFIGS}
    previous = reference_from_report(previous_report)
    return {
        "status": "OLIST_V3_CATBOOST_COMPLEXITY_SENSITIVITY",
        "branch_experiment": "read_only_development", "months": list(MONTHS),
        "feature_configuration": VARIANT, "history": "expanding", "gap_days": 45,
        "configs": {name: parameters(name) for name in CONFIGS},
        "eligibility": dict(sorted(eligibility.items())), "geographic_coverage": coverage,
        "unweighted_month_mean": means,
        "previous_reference_means": previous,
        "folds": folds,
        "limitations": [
            "Repeatedly examined development months; no independent holdout or confirmation.",
            "Three prespecified complexity variants; descriptive comparison, not a comprehensive tuning search.",
            "Existing depth-5 reference is read from a previously generated report, never refitted.",
            "Delivered-only retrospective sample; feature provenance and calibration remain unresolved.",
            "No June-August 2018 outcomes, MLflow writes, model promotion or model files.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous-report", type=Path, default=None)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite report")
        report = run(args.data_dir, args.previous_report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(json.dumps({"status": report["status"],
                          "unweighted_month_mean": report["unweighted_month_mean"],
                          "previous_reference_means": report["previous_reference_means"],
                          "output": str(args.output)}, indent=2))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(1, "CatBoost sensitivity refused: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
