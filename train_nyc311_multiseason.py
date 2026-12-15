"""Multiseason NYC 311 development experiment; no 2026 model evaluation.

Requires train_nyc311_baseline.py in the same directory and scikit-learn.
Expects closed_requests.csv and summary.json from build_nyc311_training.py.
Use 2024 March+September to fit; 2025 March+September to validate.
All 2026 records are deliberately excluded from modelling.
"""
import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from ml_common.classification import positive_probabilities
from train_nyc311_baseline import FEATURES, read_data, prep, fit_model, metrics, choose_threshold

ALLOWED_WINDOWS = {
    2024: {(3, d) for d in range(1, 8)} | {(9, d) for d in range(1, 8)},
    2025: {(3, d) for d in range(1, 8)} | {(9, d) for d in range(1, 8)},
    2026: {(9, d) for d in range(1, 8)},
}


def check_dates(folder):
    """Check the expected time windows without accessing predictions or model outputs."""
    import csv
    found = Counter()
    with (folder / "closed_requests.csv").open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            created = datetime.fromisoformat(row["created_date"])
            if (created.month, created.day) not in ALLOWED_WINDOWS.get(created.year, set()):
                raise ValueError(f"Unexpected date: {created.date()}")
            found[f"{created.year}-{created.month:02d}"] += 1
    required = {'2024-03', '2024-09', '2025-03', '2025-09', '2026-09'}
    if set(found) != required:
        raise ValueError(f"Expected five periods {sorted(required)}, found {sorted(found)}")
    return dict(sorted(found.items()))


def execute(folder):
    source_rows, labels, years, fingerprint = read_data(folder)
    period_counts = check_dates(folder)
    # No test-year rows are used for fit, validation, thresholds or metrics.
    train_ix = np.where(years == 2024)[0]
    valid_ix = np.where(years == 2025)[0]
    for name, ix in (("train", train_ix), ("validation", valid_ix)):
        if len(ix) < 100 or len(np.unique(labels[ix])) < 2:
            raise ValueError(f"Insufficient labelled observations in {name}")
    y_train, y_valid = labels[train_ix], labels[valid_ix]
    specs = {
        "constant": ("complaint_type",),
        "complaint_type_only": ("complaint_type",),
        "request_time_features": FEATURES,
    }
    validation = {}
    prob_by_model = {}
    thresholds = {}
    for kind, fields in specs.items():
        train_x = prep([source_rows[i] for i in train_ix], fields)
        valid_x = prep([source_rows[i] for i in valid_ix], fields)
        model = fit_model(kind, train_x, y_train, fields)
        probabilities = positive_probabilities(model, valid_x, feature_count=len(fields))
        threshold = choose_threshold(y_valid, probabilities)
        thresholds[kind] = threshold
        prob_by_model[kind] = probabilities
        validation[kind] = metrics(y_valid, probabilities, threshold)
    # Selection and reporting occur solely on 2025 development data.
    selected = max(specs, key=lambda k: validation[k]["average_precision_pr_auc"])
    validation_by_season = {}
    valid_periods = np.array([int(source_rows[i]['month']) for i in valid_ix])
    for month, label in ((3, "2025-03"), (9, "2025-09")):
        mask = valid_periods == month
        y = y_valid[mask]
        if len(np.unique(y)) < 2:
            raise ValueError(f"Period {label} lacks positive or negative cases")
        validation_by_season[label] = {
            kind: metrics(y, probs[mask], thresholds[kind])
            for kind, probs in prob_by_model.items()
        }
    return {
        "status": "NYC311_MULTISEASON_DEVELOPMENT_VALIDATION",
        "csv_sha256": fingerprint,
        "period_rows": period_counts,
        "train": {"year": 2024, "rows": int(len(train_ix)), "positive": int(y_train.sum())},
        "validation": {"year": 2025, "rows": int(len(valid_ix)), "positive": int(y_valid.sum())},
        "untouched_2026_rows": int(np.sum(years == 2026)),
        "selection_metric": "2025 pooled March+September average precision",
        "threshold_policy": "2025 pooled F1 maximisation; not cost-optimised",
        "models": validation,
        "selected_model": selected,
        "selected_threshold": thresholds[selected],
        "validation_by_season": validation_by_season,
        "limitations": [
            "2026 observations were loaded for integrity checks only, never scored or fitted.",
            "2026 September was evaluated in an earlier experiment and is no longer an untouched holdout.",
            "Model and threshold were chosen using 2025; these are development metrics, not final test metrics.",
            "Only two separated weeks per development year; not year-round validation.",
            "Closed-case selection bias remains; this is not an all-incoming-request classifier.",
            "Agency is not included; time-of-creation availability of other published fields needs verification.",
            "No model artefact is saved or deployed."
        ]
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        if args.output.exists():
            raise ValueError("Refusing to overwrite existing report")
        report = execute(args.dataset_dir)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        p.exit(1, f"Multiseason experiment refused: {exc}\n")


if __name__ == "__main__":
    main()
