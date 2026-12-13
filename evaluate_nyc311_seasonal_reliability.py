"""NYC 311 fixed-model development validation reliability across 2025 seasons.

Fits once on 2024 March+September, evaluates 2025 March and September.
No threshold tuning, model selection, 2026 scoring or model deployment.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from train_nyc311_baseline import FEATURES, fit_model, prep, read_data, metrics
from train_nyc311_multiseason import check_dates

FIXED_THRESHOLD = 0.40
MODEL_KIND = "request_time_features"
SEASONS = {"2025-03": 3, "2025-09": 9}


def calibration_bins(y, probabilities, n_bins=10):
    """Equal-width reliability bins; empty bins remain visible in JSON."""
    labels = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if labels.ndim != 1 or p.ndim != 1 or len(labels) != len(p) or not len(p):
        raise ValueError("Labels and scores must be nonempty matching vectors")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("Invalid labels or probabilities")
    if not isinstance(n_bins, int) or not 2 <= n_bins <= 20:
        raise ValueError("n_bins must be 2..20")
    locations = np.minimum((p * n_bins).astype(int), n_bins - 1)
    bins = []
    weighted_gap = 0.0
    for b in range(n_bins):
        mask = locations == b
        count = int(mask.sum())
        mean_score = float(p[mask].mean()) if count else None
        observed = float(labels[mask].mean()) if count else None
        if count:
            weighted_gap += (count / len(p)) * abs(mean_score - observed)
        bins.append({
            "lower": round(b / n_bins, 4),
            "upper": round((b + 1) / n_bins, 4),
            "n": count,
            "mean_probability": round(mean_score, 6) if count else None,
            "observed_rate": round(observed, 6) if count else None,
        })
    return {"ece_equal_width": round(weighted_gap, 6), "bins": bins}


def season_metrics(y, probabilities, threshold=FIXED_THRESHOLD):
    labels = np.asarray(y, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    if len(labels) < 100 or len(np.unique(labels)) != 2:
        raise ValueError("Season must have at least 100 observations and both labels")
    return {
        **metrics(labels, p, threshold),
        "mean_predicted_risk": round(float(p.mean()), 6),
        "calibration": calibration_bins(labels, p),
    }


def evaluate(folder):
    folder = Path(folder)
    rows, y, years, checksum = read_data(folder)
    periods = check_dates(folder)
    train = np.flatnonzero(years == 2024)
    valid = np.flatnonzero(years == 2025)
    if len(train) < 100 or len(valid) < 100 or len(np.unique(y[train])) != 2:
        raise ValueError("Insufficient chronological training/validation observations")
    model = fit_model(MODEL_KIND, prep([rows[i] for i in train], FEATURES), y[train], FEATURES)
    # 2026 is present for input consistency only: never passed to model.predict_proba.
    val_prob = model.predict_proba(prep([rows[i] for i in valid], FEATURES))[:, 1]
    pooled = season_metrics(y[valid], val_prob)
    season = {}
    valid_months = np.array([int(rows[i]["month"]) for i in valid])
    for label, month in SEASONS.items():
        within = valid_months == month
        if not np.any(within):
            raise ValueError("Missing validation season " + label)
        season[label] = season_metrics(y[valid][within], val_prob[within])
    march, september = season["2025-03"], season["2025-09"]
    return {
        "status": "NYC311_2025_SEASONAL_RELIABILITY_DIAGNOSTIC",
        "csv_sha256": checksum,
        "period_counts": periods,
        "train_year": 2024,
        "validation_year": 2025,
        "model": MODEL_KIND,
        "feature_order": list(FEATURES),
        "threshold": FIXED_THRESHOLD,
        "threshold_policy": "Fixed previously reported development threshold; not retuned by season",
        "test_2026_scored": False,
        "pooled_2025": pooled,
        "by_season": season,
        "september_minus_march": {
            "prevalence": round(september["positive_rate"] - march["positive_rate"], 6),
            "average_precision": round(september["average_precision_pr_auc"] -
                                       march["average_precision_pr_auc"], 6),
            "roc_auc": round(september["roc_auc"] - march["roc_auc"], 6),
            "brier": round(september["brier_score"] - march["brier_score"], 6),
            "ece": round(september["calibration"]["ece_equal_width"] -
                         march["calibration"]["ece_equal_width"], 6),
        },
        "limitations": [
            "These are 2025 development diagnostics, not an untouched external test.",
            "Only one March and one September week; seasonal and calendar effects are confounded.",
            "ECE depends on 10 fixed-width bins and can be unstable for small groups.",
            "Absolute average precision changes with event prevalence; interpret alongside base rate.",
            "Completed-case selection and prediction-time feature provenance remain unresolved.",
            "2026 was already evaluated in an earlier experiment and is not reused here.",
            "No threshold or model updates are made from these results.",
        ],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Report already exists; refusing to overwrite")
    report = evaluate(args.dataset_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "train_year": report["train_year"],
        "validation_year": report["validation_year"],
        "test_2026_scored": False,
        "september_minus_march": report["september_minus_march"],
        "report_path": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
