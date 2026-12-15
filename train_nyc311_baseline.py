"""Leakage-conscious closed-case NYC 311 baseline with year-based holdout.

Input: closed_requests.csv and summary.json produced by build_nyc311_training.py.
No 2026 data is used for fitting, model selection, or threshold selection.
2024 = fit; 2025 = validation; 2026 = final test.
Requires: pip install scikit-learn
"""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ml_common.integrity import sha256_file
from ml_common.metrics import probability_scores
from ml_common.classification import fit_binary

FEATURES = ("complaint_type", "borough", "channel", "hour", "weekday", "month")
COLUMNS = set(FEATURES) | {"created_date", "over_72h"}
TRAIN_YEAR, VALID_YEAR, TEST_YEAR = 2024, 2025, 2026


def read_data(folder):
    file = folder / "closed_requests.csv"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if sha256_file(file) != summary.get("csv_sha256"):
        raise ValueError("CSV checksum differs from dataset summary; refusing analysis")
    rows, labels, years = [], [], []
    with file.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not COLUMNS.issubset(set(reader.fieldnames or [])):
            raise ValueError("Missing required columns")
        for r in reader:
            date = datetime.fromisoformat(r["created_date"])
            label = int(r["over_72h"])
            if label not in (0, 1):
                raise ValueError("Invalid binary label")
            if date.year not in (TRAIN_YEAR, VALID_YEAR, TEST_YEAR):
                raise ValueError("Unexpected year: " + str(date.year))
            if date.hour != int(r["hour"]) or date.weekday() != int(r["weekday"]) or date.month != int(r["month"]):
                raise ValueError("Creation-time feature mismatch")
            rows.append({name: str(r.get(name) or "UNKNOWN") for name in FEATURES})
            labels.append(label)
            years.append(date.year)
    if len(rows) != summary.get("model_rows") or sum(labels) != summary.get("positive_rows"):
        raise ValueError("CSV totals differ from build summary")
    if len(set(years)) != 3:
        raise ValueError("All three years must be present")
    return rows, np.array(labels, dtype=int), np.array(years, dtype=int), summary["csv_sha256"]


def prep(rows, fields):
    # Force all fields to categorical strings; the learned categories come only from 2024.
    return np.array([[r[f] for f in fields] for r in rows], dtype=object)


def make_model(kind, fields):
    if kind == "constant":
        model = DummyClassifier(strategy="prior")
    else:
        model = Pipeline([
            ("encode", ColumnTransformer([
                ("categories", Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]), list(range(len(fields))))
            ])),
            ("model", LogisticRegression(max_iter=300, solver="lbfgs", class_weight=None)),
        ])
    return model


def fit_model(kind, x_train, y_train, fields):
    return fit_binary(make_model(kind, fields), x_train, y_train)


def metrics(y, probs, threshold=0.5):
    pred = (probs >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    tn, fp, fn, tp = (int(z) for z in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    common = probability_scores(y, probs, allow_single_class=True)
    return {
        "n": int(len(y)), "positive": int(y.sum()), "positive_rate": round(float(y.mean()), 6),
        "average_precision_pr_auc": common["average_precision"],
        "roc_auc": common["roc_auc"],
        "brier_score": common["brier_score"],
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision), 6), "recall": round(float(recall), 6),
        "f1": round(float(f1), 6), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def choose_threshold(y, probs):
    # Threshold is selected strictly on the 2025 validation set (not the test set).
    candidates = np.linspace(0.05, 0.95, 19)
    scores = [(metrics(y, probs, float(t))["f1"], -abs(float(t) - 0.5), float(t)) for t in candidates]
    return max(scores)[2]


def run(folder):
    rows, labels, years, fingerprint = read_data(folder)
    subsets = {year: np.where(years == year)[0] for year in (TRAIN_YEAR, VALID_YEAR, TEST_YEAR)}
    for year, idx in subsets.items():
        if len(idx) < 50 or len(set(labels[idx])) < 2:
            raise ValueError(f"Year {year} lacks sufficient positive and negative cases")
    specs = {
        "constant": ("complaint_type",),
        "complaint_type_only": ("complaint_type",),
        "request_time_features": FEATURES,
    }
    fitted, validation, threshold_by_model = {}, {}, {}
    for kind, fields in specs.items():
        train_x = prep([rows[i] for i in subsets[TRAIN_YEAR]], fields)
        valid_x = prep([rows[i] for i in subsets[VALID_YEAR]], fields)
        model = fit_model(kind, train_x, labels[subsets[TRAIN_YEAR]], fields)
        fitted[kind] = (model, fields)
        prob_valid = model.predict_proba(valid_x)[:, 1]
        t = choose_threshold(labels[subsets[VALID_YEAR]], prob_valid)
        threshold_by_model[kind] = t
        validation[kind] = metrics(labels[subsets[VALID_YEAR]], prob_valid, t)
    # Select on validation PR-AUC only, with simplest model winning ties.
    selection_order = list(specs)
    best = max(selection_order, key=lambda k: validation[k]["average_precision_pr_auc"])
    model, fields = fitted[best]
    test_x = prep([rows[i] for i in subsets[TEST_YEAR]], fields)
    probs = model.predict_proba(test_x)[:, 1]
    test_metrics = metrics(labels[subsets[TEST_YEAR]], probs, threshold_by_model[best])
    cohorts = {str(year): {"rows": int(len(idx)), "positive": int(labels[idx].sum()),
                           "positive_rate": round(float(labels[idx].mean()), 6)}
               for year, idx in subsets.items()}
    return {
        "status": "NYC311_CHRONOLOGICAL_BASELINE",
        "csv_sha256": fingerprint,
        "cohorts": cohorts,
        "design": {"train": "2024-09-01 to 2024-09-07", "validation": "2025-09-01 to 2025-09-07",
                   "test": "2026-09-01 to 2026-09-07", "selection_metric": "2025 average precision (PR-AUC)",
                   "threshold_policy": "2025 F1 search; illustrative, not cost-optimised"},
        "validation_models": validation,
        "selected_model": best,
        "test_selected_model": test_metrics,
        "warnings": [
            "Completed-case subset: not an all-incoming-request classifier.",
            "Only one calendar week per year; day mix, seasonality and public holidays limit generalisation.",
            "Published field values might have changed since case creation; request-time availability is not proven.",
            "2026 was not used to train, select the model, or choose the threshold.",
            "No fitted model persisted; no production deployment implied."
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    try:
        report = run(args.dataset_dir)
        if args.output:
            if args.output.exists():
                raise ValueError("Refusing to overwrite an existing report")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as e:
        parser.exit(1, "Baseline refused: " + str(e) + "\n")


if __name__ == "__main__":
    main()
