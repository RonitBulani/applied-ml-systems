"""Olist development-only temporal sigmoid-calibration diagnostic.

For each predeclared validation month, fit a base logistic model on data that
predates the preceding calibration month by 45 days (and has matured labels).
Fit a sigmoid calibrator on preceding-month orders whose actual deliveries
occurred before validation begins. Evaluate both the *same* base model and
its calibrated probabilities in the future validation month. The earlier
45-day reference model is separately reported, never used to fit calibrator.

Not a model-selection claim: only completed deliveries, provisional attributes,
and the previously examined final period is never scored.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from compare_olist_promise_features import load_cases, make_model
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_windows import (
    PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_boundaries, fold_indices
)

MODELS = ("purchase_time_location", "purchase_time_cart_promise_provisional")
METRICS = ("average_precision", "roc_auc", "brier_score")
BUDGETS = (0.05, 0.10)


def previous_month(month):
    start = datetime.strptime(month, "%Y-%m")
    prior_last_day = start.fromordinal(start.toordinal() - 1)
    return prior_last_day.strftime("%Y-%m")


def temporal_indices(cases, month, gap_days=PURCHASE_GAP_DAYS):
    if month not in VALIDATION_MONTHS or gap_days != PURCHASE_GAP_DAYS:
        raise ValueError("Only fixed development folds with 45-day gap permitted")
    cal_month = previous_month(month)
    cal_start, cal_end, base_purchase_cutoff = fold_boundaries(cal_month, gap_days)
    valid_start, valid_end, _ = fold_boundaries(month, gap_days)
    if cal_end != valid_start:
        raise ValueError("Calibration month must immediately precede validation")
    base_train = [i for i, (purchase, delivered, _, _) in enumerate(cases)
                  if purchase < base_purchase_cutoff and delivered < cal_start]
    calibration_rows = [i for i, (purchase, delivered, _, _) in enumerate(cases)
                        if cal_start <= purchase < cal_end and delivered < valid_start]
    validation_rows = [i for i, (purchase, _, _, _) in enumerate(cases)
                       if valid_start <= purchase < valid_end]
    reference_train, reference_valid = fold_indices(cases, month, gap_days)
    if validation_rows != reference_valid:
        raise ValueError("Validation indices differ from original reference")
    if set(base_train) & set(calibration_rows) or set(base_train) & set(validation_rows) or set(calibration_rows) & set(validation_rows):
        raise ValueError("Data groups overlap")
    if any(cases[i][1] >= cal_start for i in base_train):
        raise ValueError("Immature base-training outcome")
    if any(cases[i][1] >= valid_start for i in calibration_rows):
        raise ValueError("Immature calibration outcome")
    return {
        "calibration_month": cal_month,
        "base_purchase_cutoff_exclusive": base_purchase_cutoff.isoformat(),
        "base_label_cutoff_exclusive": cal_start.isoformat(),
        "calibration_label_cutoff_exclusive": valid_start.isoformat(),
        "base_train": base_train,
        "calibration": calibration_rows,
        "validation": validation_rows,
        "reference_train": reference_train,
    }


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate_sigmoid(cal_probs, cal_labels, valid_probs):
    labels = np.asarray(cal_labels, dtype=int)
    if len(labels) < 100 or set(labels.tolist()) != {0, 1}:
        raise ValueError("Calibration labels need 100+ rows and both classes")
    calibrator = LogisticRegression(max_iter=500)
    calibrator.fit(logit(cal_probs), labels)
    return calibrator.predict_proba(logit(valid_probs))[:, 1]


def summary(y, prob):
    m = evaluate(y, prob)
    c = calibration(y, prob)
    return {
        "metrics": m,
        "calibration": c,
        "alert_budgets": {
            f"top_{int(b * 100)}_percent": top_budget(y, prob, b)
            for b in BUDGETS
        },
    }


def run(folder):
    cases, eligibility = load_cases(folder)
    x = np.asarray([r[2] for r in cases], dtype=object)
    y = np.asarray([r[3] for r in cases], dtype=int)
    folds = []
    for month in VALIDATION_MONTHS:
        indices = temporal_indices(cases, month)
        bt = indices["base_train"]
        cal = indices["calibration"]
        val = indices["validation"]
        rt = indices["reference_train"]
        if min(len(bt), len(cal), len(val), len(rt)) < 100:
            raise ValueError(f"Insufficient rows for {month}")
        for part in (bt, cal, val, rt):
            if set(y[part].tolist()) != {0, 1}:
                raise ValueError(f"Both classes required for {month}")
        models = {}
        for name in MODELS:
            # Base model is held fixed while calibrator is fitted separately.
            base = make_model(name)
            base.fit(x[bt], y[bt])
            cal_p = base.predict_proba(x[cal])[:, 1]
            val_p = base.predict_proba(x[val])[:, 1]
            corrected_p = calibrate_sigmoid(cal_p, y[cal], val_p)
            # Historical 45-day fold is displayed only as a reference.
            reference = make_model(name)
            reference.fit(x[rt], y[rt])
            reference_p = reference.predict_proba(x[val])[:, 1]
            models[name] = {
                "inner_train_uncalibrated": summary(y[val], val_p),
                "inner_train_sigmoid_calibrated": summary(y[val], corrected_p),
                "original_45day_reference_uncalibrated": summary(y[val], reference_p),
            }
        folds.append({
            "validation_month": month,
            "calibration_month": indices["calibration_month"],
            "inner_training_rows": len(bt),
            "inner_training_late": int(y[bt].sum()),
            "matured_calibration_rows": len(cal),
            "matured_calibration_late": int(y[cal].sum()),
            "reference_training_rows": len(rt),
            "validation_rows": len(val),
            "validation_late": int(y[val].sum()),
            "cutoffs": {k: indices[k] for k in (
                "base_purchase_cutoff_exclusive",
                "base_label_cutoff_exclusive",
                "calibration_label_cutoff_exclusive")},
            "models": models,
        })
    means = {}
    for model in MODELS:
        means[model] = {}
        for variant in (
            "inner_train_uncalibrated",
            "inner_train_sigmoid_calibrated",
            "original_45day_reference_uncalibrated",
        ):
            means[model][variant] = {
                **{
                    m: round(float(np.mean([f["models"][model][variant]["metrics"][m] for f in folds])), 6)
                    for m in METRICS
                },
                "ece_10bins": round(float(np.mean([
                    f["models"][model][variant]["calibration"]["expected_calibration_error_10_bins"]
                    for f in folds
                ])), 6),
                **{
                    f"top_{int(b * 100)}_percent_{stat}": round(float(np.mean([
                        f["models"][model][variant]["alert_budgets"][f"top_{int(b * 100)}_percent"][stat]
                        for f in folds
                    ])), 6)
                    for b in BUDGETS for stat in ("precision", "recall")
                },
            }
    return {
        "status": "OLIST_TEMPORAL_SIGMOID_CALIBRATION_DEVELOPMENT",
        "evaluation": "Fixed preceding-month calibration, matured before future validation",
        "months": list(VALIDATION_MONTHS),
        "original_purchase_gap_days": PURCHASE_GAP_DAYS,
        "models": list(MODELS),
        "eligibility": dict(sorted(eligibility.items())),
        "folds": folds,
        "unweighted_fold_mean": means,
        "limitations": [
            "This test has never used June-August 2018 as a fresh holdout.",
            "Calibrator fitted on preceding month with only known outcomes; newer unresolved orders omitted.",
            "Inner base training is older/smaller than original reference; assess matched inner uncalibrated versus calibrated, not only original reference.",
            "One calibration month may not represent the next month under distribution drift.",
            "Completion-only selection bias and historical feature provenance remain.",
            "No saved deployable model, no threshold tuning, no MLflow updates.",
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
        with args.output.open("x", encoding="utf-8") as dest:
            json.dump(result, dest, indent=2)
            dest.write("\n")
        print(json.dumps({
            "status": result["status"],
            "output": str(args.output),
            "unweighted_fold_mean": result["unweighted_fold_mean"],
        }, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Olist calibration refused: {exc}\n")


if __name__ == "__main__":
    main()
