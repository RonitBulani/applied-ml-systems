"""Prespecified Olist 0/30/45-day purchase-gap sensitivity on development folds.

Read-only comparison; every training delivery must precede fold start.
No new test scoring, no model saving and no changes to v1 MLflow runs.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from compare_olist_promise_features import load_cases, make_model
from evaluate_olist_windows import VALIDATION_MONTHS, evaluate, fold_boundaries, fold_indices

GAPS = (0, 30, 45)
MODELS = ("purchase_time_location", "purchase_time_cart_promise_provisional")
METRICS = ("average_precision", "roc_auc", "brier_score")


def cohort_accounting(cases, month, gap):
    start, _, cutoff = fold_boundaries(month, gap)
    matured_prior = [i for i, (purchase, delivered, _, _) in enumerate(cases)
                     if purchase < start and delivered < start]
    excluded_by_gap = sum(cases[i][0] >= cutoff for i in matured_prior)
    train, validation = fold_indices(cases, month, gap)
    if len(train) + excluded_by_gap != len(matured_prior):
        raise ValueError("Training-gap accounting did not reconcile")
    if any(cases[i][1] >= start for i in train):
        raise ValueError("Future delivery outcome included in training")
    if any(cases[i][0] >= cutoff for i in train):
        raise ValueError("Purchase gap violated")
    if any(cases[i][0] >= start for i in train):
        raise ValueError("Training purchase not before fold")
    return train, validation, len(matured_prior), excluded_by_gap


def run(folder, months=VALIDATION_MONTHS, gaps=GAPS):
    if tuple(months) != VALIDATION_MONTHS:
        raise ValueError("Fixed development months must not change")
    if tuple(gaps) != GAPS:
        raise ValueError("Prespecified gaps must be 0, 30 and 45 days in that order")
    cases, eligibility = load_cases(folder)
    x = np.asarray([c[2] for c in cases], dtype=object)
    y = np.asarray([c[3] for c in cases], dtype=int)
    records = []
    for month in months:
        validation_index = None
        for gap in gaps:
            train, valid, matured, excluded = cohort_accounting(cases, month, gap)
            if validation_index is None:
                validation_index = valid
            elif validation_index != valid:
                raise ValueError("Gap comparison changed validation population")
            if min(len(train), len(valid)) < 100 or len(np.unique(y[train])) < 2 or len(np.unique(y[valid])) < 2:
                raise ValueError(f"{month} gap {gap}: insufficient observations/labels")
            results = {}
            for name in MODELS:
                model = make_model(name)
                model.fit(x[train], y[train])
                results[name] = evaluate(y[valid], model.predict_proba(x[valid])[:, 1])
            records.append({
                "validation_month": month,
                "purchase_gap_days": gap,
                "matured_prior_orders_before_gap": matured,
                "excluded_only_by_purchase_gap": excluded,
                "training_rows": len(train),
                "training_late": int(y[train].sum()),
                "validation_rows": len(valid),
                "validation_late": int(y[valid].sum()),
                "models": results,
            })
    summary = {}
    for gap in gaps:
        these = [record for record in records if record["purchase_gap_days"] == gap]
        summary[str(gap)] = {
            "mean_training_rows": round(float(np.mean([f["training_rows"] for f in these])), 2),
            "mean_matured_excluded_by_gap": round(float(np.mean([f["excluded_only_by_purchase_gap"] for f in these])), 2),
            "models": {
                name: {
                    metric: round(float(np.mean([f["models"][name][metric] for f in these])), 6)
                    for metric in METRICS
                }
                for name in MODELS
            },
        }
    return {
        "status": "OLIST_PRESPECIFIED_TRAINING_GAP_SENSITIVITY",
        "purpose": "Quantify sample loss and stability under 0-, 30-, and 45-day training purchase gaps",
        "validation_months": list(months),
        "purchase_gaps_days": list(gaps),
        "models": list(MODELS),
        "eligibility": dict(sorted(eligibility.items())),
        "fold_gap_records": records,
        "unweighted_fold_means_by_gap": summary,
        "constraints": [
            "Training label maturity always requires actual delivery before validation start.",
            "45-day policy is original reference; this is descriptive sensitivity, not automatic gap selection.",
            "Development validation rows identical across gap settings.",
            "All model parameters, preprocessing and coefficients refit on each fold's training subset only.",
            "Promised date is documented as communicated at purchase but retrospective immutability is unverified.",
            "Final cart attributes are unverified purchase-time proxies.",
            "Delivered-only retrospective sample introduces selection bias.",
            "June-August 2018 is previously examined, excluded here, and not an untouched holdout.",
            "No thresholds tuned, models saved or MLflow runs created.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite existing output")
        result = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({
            "status": result["status"],
            "output": str(args.output),
            "validation_months": result["validation_months"],
            "gaps": result["purchase_gaps_days"],
            "unweighted_fold_means_by_gap": result["unweighted_fold_means_by_gap"],
        }, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Olist gap sensitivity refused: {exc}\n")


if __name__ == "__main__":
    main()
