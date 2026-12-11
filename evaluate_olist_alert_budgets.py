"""Evaluate fixed Olist alert budgets and calibration on development folds only.

Top-risk budgets are predeclared (5%, 10%), not threshold-tuned. The original
45-day training purchase gap and outcome maturity safeguard are unchanged.
No final-period scoring, model saving or MLflow modification.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from compare_olist_promise_features import VARIANTS, load_cases, make_model
from evaluate_olist_windows import PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_indices

BUDGETS = (0.05, 0.10)
CALIBRATION_EDGES = tuple(np.linspace(0.0, 1.0, 11))
METRICS = ("average_precision", "roc_auc", "brier_score")


def validate_predictions(y, probability):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if y.ndim != 1 or probability.ndim != 1 or len(y) != len(probability) or len(y) == 0:
        raise ValueError("Labels and predictions must be nonempty matching vectors")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(probability).all():
        raise ValueError("Invalid labels or nonfinite probabilities")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("Probabilities must be in [0,1]")
    return y, probability


def top_budget(y, probability, budget):
    y, probability = validate_predictions(y, probability)
    if not 0 < budget <= 1:
        raise ValueError("Budget must be in (0,1]")
    n = len(y)
    k = max(1, math.ceil(n * budget))
    # Stable sort; ties resolved by original validation-row order.
    ranking = np.argsort(-probability, kind="stable")
    captured = int(y[ranking[:k]].sum())
    positives = int(y.sum())
    precision = captured / k
    recall = captured / positives if positives else None
    base_rate = positives / n
    return {
        "target_fraction": budget,
        "selected_rows": k,
        "actual_fraction": round(k / n, 6),
        "late_in_selected": captured,
        "precision": round(precision, 6),
        "recall": round(recall, 6) if recall is not None else None,
        "lift_vs_prevalence": round(precision / base_rate, 6) if base_rate else None,
        "cutoff_probability": round(float(probability[ranking[k - 1]]), 6),
        "boundary_tie_count": int(np.sum(probability == probability[ranking[k - 1]])),
    }


def calibration(y, probability):
    y, probability = validate_predictions(y, probability)
    bin_ix = np.minimum(np.floor(probability * 10).astype(int), 9)
    bins = []
    ece = 0.0
    for i in range(10):
        selected = bin_ix == i
        count = int(selected.sum())
        avg = float(np.mean(probability[selected])) if count else None
        observed = float(np.mean(y[selected])) if count else None
        if count:
            ece += (count / len(y)) * abs(avg - observed)
        bins.append({
            "lower_inclusive": round(i / 10, 1),
            "upper_exclusive_except_last": round((i + 1) / 10, 1),
            "orders": count,
            "mean_probability": round(avg, 6) if avg is not None else None,
            "observed_late_rate": round(observed, 6) if observed is not None else None,
        })
    if sum(b["orders"] for b in bins) != len(y):
        raise ValueError("Calibration bins did not reconcile")
    return {
        "bins": bins,
        "expected_calibration_error_10_bins": round(ece, 6),
        "overall_mean_predicted": round(float(np.mean(probability)), 6),
        "overall_observed": round(float(np.mean(y)), 6),
    }


def run(folder, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if tuple(months) != VALIDATION_MONTHS or gap_days != PURCHASE_GAP_DAYS:
        raise ValueError("Development months and 45-day reference gap are fixed")
    cases, eligibility = load_cases(folder)
    x = np.asarray([r[2] for r in cases], dtype=object)
    y = np.asarray([r[3] for r in cases], dtype=int)
    folds = []
    for month in months:
        train, validation_ix = fold_indices(cases, month, gap_days)
        if min(len(train), len(validation_ix)) < 100:
            raise ValueError("Insufficient rows in " + month)
        if len(np.unique(y[train])) < 2 or len(np.unique(y[validation_ix])) < 2:
            raise ValueError("Both labels required for " + month)
        models = {}
        for name in VARIANTS:
            model = make_model(name)
            model.fit(x[train], y[train])
            probability = model.predict_proba(x[validation_ix])[:, 1]
            models[name] = {
                "metrics": evaluate(y[validation_ix], probability),
                "alert_budgets": {
                    f"top_{int(budget * 100)}_percent": top_budget(y[validation_ix], probability, budget)
                    for budget in BUDGETS
                },
                "calibration": calibration(y[validation_ix], probability),
            }
        folds.append({
            "validation_month": month, "training_rows": len(train),
            "validation_rows": len(validation_ix), "validation_late": int(y[validation_ix].sum()),
            "models": models,
        })
    means = {}
    for name in VARIANTS:
        means[name] = {
            **{
                metric: round(float(np.mean([f["models"][name]["metrics"][metric] for f in folds])), 6)
                for metric in METRICS
            },
            "expected_calibration_error_10_bins": round(float(np.mean([
                f["models"][name]["calibration"]["expected_calibration_error_10_bins"]
                for f in folds
            ])), 6),
        }
        for budget in BUDGETS:
            key = f"top_{int(budget * 100)}_percent"
            means[name][key] = {
                metric: round(float(np.mean([f["models"][name]["alert_budgets"][key][metric] for f in folds])), 6)
                for metric in ("precision", "recall", "lift_vs_prevalence")
            }
    return {
        "status": "OLIST_DEVELOPMENT_ALERT_BUDGET_AND_CALIBRATION",
        "validation_months": list(months),
        "purchase_gap_days": gap_days,
        "predeclared_alert_budgets": list(BUDGETS),
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds,
        "unweighted_fold_mean": means,
        "notes": [
            "Top-risk alert budget uses ceil(fraction * validation rows); ties resolved by stable original row order.",
            "Alert precision and recall are calculated on retrospective delivered-only labels.",
            "Ten fixed-width probability bins estimate calibration; empty bins reported, not interpolated.",
            "ECE depends on chosen bins and does not replace calibration plots, Brier score or prospectively tested reliability.",
            "Constant model alert rankings are tied; resulting top-k precision depends on stable row order and is not a meaningful ranking benchmark.",
            "Promised delivery and cart attributes have retrospective availability limitations.",
            "June-August 2018 already examined; excluded from model fitting and scoring.",
            "No threshold tuning, no model saving and no MLflow updates.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite report")
        result = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
        print(json.dumps({
            "status": result["status"],
            "output": str(args.output),
            "unweighted_fold_mean": result["unweighted_fold_mean"],
        }, indent=2))
    except (ValueError, OSError, TypeError, KeyError) as exc:
        parser.exit(1, f"Olist alert evaluation refused: {exc}\n")


if __name__ == "__main__":
    main()
