"""Read-only Olist geographic feature comparison on nine development months.

No model promotion, no MLflow writes, no June-August outcomes. All geographic
features and archived checkout values are unverified historical proxies.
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

from ablate_olist_v3 import BASE_CATEGORICAL, BASE_NUMERIC, GEO_COLUMN, build_model
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_rolling_origin_v3 import MONTHS, indices
from evaluate_olist_windows import evaluate
from olist_geo_model_features_v3 import GEO_FIRST_COLUMN, GEO_NAMES, load_geo_cases

VARIANTS = ("existing_cart_promise_logistic", "plus_seller_relation",
            "plus_distance", "plus_seller_distance", "plus_seller_distance_interaction")
HISTORY = "expanding"


def feature_columns(variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown variant")
    cats = list(BASE_CATEGORICAL)
    nums = list(BASE_NUMERIC)
    if variant in ("plus_seller_relation", "plus_seller_distance", "plus_seller_distance_interaction"):
        cats.append(GEO_COLUMN)
    if "distance" in variant:
        nums.extend(range(GEO_FIRST_COLUMN, GEO_FIRST_COLUMN + 3))
    if variant == "plus_seller_distance_interaction":
        nums.append(GEO_FIRST_COLUMN + 3)
    return cats, nums


def estimator(variant):
    if variant in ("existing_cart_promise_logistic", "plus_seller_relation"):
        return build_model(variant)
    cats, nums = feature_columns(variant)
    return Pipeline([
        ("features", ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cats),
            ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")),
                                  ("scale", StandardScaler())]), nums),
        ])),
        ("classifier", LogisticRegression(max_iter=500)),
    ])


def summarize(folds):
    keys = ("roc_auc", "average_precision", "brier_score", "ece_10_bins", "top10_recall")
    means = {}
    for variant in VARIANTS:
        means[variant] = {key: round(float(np.mean([
            f["models"][variant]["metrics"][key] if key in keys[:3] else f["models"][variant][key]
            for f in folds])), 6) for key in keys}
    ref = means[VARIANTS[0]]
    delta = {v: {k: round(means[v][k] - ref[k], 6) for k in keys} for v in VARIANTS[1:]}
    return means, delta


def run(folder):
    cases, eligibility, coverage = load_geo_cases(folder)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    if x.ndim != 2 or x.shape[1] != GEO_FIRST_COLUMN + len(GEO_NAMES):
        raise ValueError("Unexpected geographic feature schema")
    folds = []
    for month in MONTHS:
        tr, va, start, cutoff, lower = indices(cases, month, HISTORY)
        if min(len(tr), len(va)) < 100 or set(y[tr]) != {0, 1} or set(y[va]) != {0, 1}:
            raise ValueError("Insufficient fold data: " + month)
        if any(cases[i][0] >= cutoff or cases[i][1] >= start for i in tr):
            raise ValueError("Training outcome maturity violated")
        scored = {}
        for variant in VARIANTS:
            model = estimator(variant)
            model.fit(x[tr], y[tr])
            p = model.predict_proba(x[va])[:, 1]
            scored[variant] = {
                "metrics": evaluate(y[va], p),
                "ece_10_bins": calibration(y[va], p)["expected_calibration_error_10_bins"],
                "top10_recall": top_budget(y[va], p, 0.10)["recall"],
            }
        folds.append({"month": month, "train_rows": len(tr), "validation_rows": len(va),
                      "validation_late": int(y[va].sum()), "models": scored})
    means, delta = summarize(folds)
    return {
        "status": "OLIST_V3_GEOSPATIAL_DEVELOPMENT_ABLATION", "months": list(MONTHS),
        "history": HISTORY, "gap_days": 45,
        "eligibility": dict(sorted(eligibility.items())), "geographic_coverage": coverage,
        "geographic_feature_order": list(GEO_NAMES),
        "geographic_quality_flag": "Prefix spread >50km or state discrepancy; fixed before development evaluation",
        "unweighted_month_mean": means, "delta_vs_reference": delta, "folds": folds,
        "limitations": [
            "Previous development months are repeatedly examined, not independent holdout.",
            "Orders remain retrospective delivered-only with selection bias.",
            "Geolocation centroid, cart, seller assignment and promise lack verified point-in-time provenance.",
            "Distance is straight-line ZIP-prefix proxy, not a route or causal effect.",
            "Missing geography is imputed within training folds, not filtered out.",
            "This does not validate calibration for deployment or model operational readiness.",
            "June-August 2018 outcomes excluded; no model binaries or MLflow writes.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing overwrite")
        report = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(report, out, indent=2)
            out.write("\n")
        print(json.dumps({"status": report["status"],
                          "geographic_coverage": report["geographic_coverage"],
                          "unweighted_month_mean": report["unweighted_month_mean"],
                          "delta_vs_reference": report["delta_vs_reference"],
                          "output": str(args.output)}, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as e:
        p.exit(1, f"Olist geo comparison refused: {e}\n")


if __name__ == "__main__":
    main()
