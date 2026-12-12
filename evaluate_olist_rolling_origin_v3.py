"""Olist rolling-origin development comparison: expanding vs 180/365-day history.

Read-only: no model binaries, MLflow writes, or previously inspected June-August
2018 outcomes used. Order-level retrospective labels and provisional features;
this is NOT an independent deployment validation.
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from ablate_olist_v3 import build_model
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_windows import PURCHASE_GAP_DAYS, evaluate, fold_boundaries
from olist_v3_features import load_cases

MONTHS = ("2017-09", "2017-10", "2017-11", "2017-12", "2018-01",
          "2018-02", "2018-03", "2018-04", "2018-05")
HISTORIES = ("expanding", "rolling_180d", "rolling_365d")
VARIANTS = ("existing_cart_promise_logistic", "plus_seller_relation")
MIN_TRAIN = 100
MIN_VALID = 100


def indices(cases, month, history, gap_days=PURCHASE_GAP_DAYS):
    """A fold's training labels must have matured before validation starts.

    Rolling window is measured backward from the last permitted purchase,
    rather than the validation date; this makes histories comparable at their
    actual latest eligible purchase time.
    """
    if month not in MONTHS or history not in HISTORIES:
        raise ValueError("Unapproved month/history")
    if gap_days != PURCHASE_GAP_DAYS:
        raise ValueError("Fixed 45-day gap required")
    start, end, purchase_cutoff = fold_boundaries(month, gap_days)
    days = None if history == "expanding" else int(history.split("_")[1][:-1])
    lower = None if days is None else purchase_cutoff - timedelta(days=days)
    train = [i for i, (purchase, delivered, _, _) in enumerate(cases)
             if (lower is None or purchase >= lower) and purchase < purchase_cutoff
             and delivered < start]
    valid = [i for i, (purchase, _, _, _) in enumerate(cases)
             if start <= purchase < end]
    return train, valid, start, purchase_cutoff, lower


def run(data_dir, months=MONTHS):
    if tuple(months) != MONTHS:
        raise ValueError("Only nine pre-June-2018 development months allowed")
    cases, eligibility = load_cases(data_dir)
    x = np.asarray([case[2] for case in cases], dtype=object)
    y = np.asarray([case[3] for case in cases], dtype=int)
    folds = []
    for month in months:
        for history in HISTORIES:
            tr, va, start, cutoff, lower = indices(cases, month, history)
            if len(tr) < MIN_TRAIN or len(va) < MIN_VALID:
                raise ValueError(f"Insufficient observations: {month} {history}")
            if set(y[tr]) != {0, 1} or set(y[va]) != {0, 1}:
                raise ValueError(f"Both classes required: {month} {history}")
            if any(cases[i][0] >= cutoff or cases[i][1] >= start or
                   (lower is not None and cases[i][0] < lower) for i in tr):
                raise ValueError("Training time or maturity guard failed")
            results = {}
            for variant in VARIANTS:
                estimator = build_model(variant)
                estimator.fit(x[tr], y[tr])
                p = estimator.predict_proba(x[va])[:, 1]
                results[variant] = {
                    "metrics": evaluate(y[va], p),
                    "ece_10_bins": calibration(y[va], p)["expected_calibration_error_10_bins"],
                    "top10_recall": top_budget(y[va], p, 0.10)["recall"],
                }
            folds.append({
                "month": month, "history": history,
                "train_rows": len(tr), "train_late": int(y[tr].sum()),
                "validation_rows": len(va), "validation_late": int(y[va].sum()),
                "training_purchase_cutoff_exclusive": cutoff.isoformat(),
                "training_outcomes_known_before": start.isoformat(),
                "training_purchase_lower_inclusive": lower.isoformat() if lower else None,
                "models": results,
            })
    metrics = ("roc_auc", "average_precision", "brier_score", "ece_10_bins", "top10_recall")
    means = {}
    for history in HISTORIES:
        means[history] = {}
        subset = [f for f in folds if f["history"] == history]
        for variant in VARIANTS:
            def measure(f, metric):
                m = f["models"][variant]
                return m["metrics"][metric] if metric in ("roc_auc", "average_precision", "brier_score") else m[metric]
            means[history][variant] = {k: round(float(np.mean([measure(f, k) for f in subset])), 6)
                                       for k in metrics}
    return {
        "status": "OLIST_V3_ROLLING_ORIGIN_DEVELOPMENT",
        "scope": "Nine overlapping development validation months; completed delivered orders only",
        "months": list(months), "histories": list(HISTORIES), "variants": list(VARIANTS),
        "purchase_gap_days": PURCHASE_GAP_DAYS,
        "rolling_window_definition": "Lookback before earliest allowed purchase cutoff (validation_start minus 45 days)",
        "eligibility": dict(sorted(eligibility.items())),
        "unweighted_month_mean": means, "folds": folds,
        "limitations": [
            "Previously examined development period; not independent final confirmation.",
            "Validation months share overlapping training sets; means are descriptive, not independent replicates.",
            "Only delivered orders are labelled and evaluated; selection bias remains.",
            "Seller, cart, and promise features are retrospective and lack verified purchase-time snapshots.",
            "Outcomes are known before training fold cutoff, but incomplete/reopened events may remain unobserved.",
            "June-August 2018 excluded; no MLflow runs, persisted model artifacts, threshold tuning or deployment.",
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
        report = run(args.data_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(json.dumps({"status": report["status"], "months": report["months"],
                          "unweighted_month_mean": report["unweighted_month_mean"],
                          "output": str(args.output)}, indent=2))
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, "Olist rolling-origin comparison refused: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
