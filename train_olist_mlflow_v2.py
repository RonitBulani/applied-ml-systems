"""Fit Olist development models inside MLflow runs (not retrospective imports).

No raw rows, model binaries, or post-May-2018 outcomes are logged. Training is
limited to five historical development folds, with a 45-day purchase gap and
delivery outcomes known before the fold cutoff. The SQLite backend must exist.
"""
import argparse
import hashlib
import json
import platform
import sys
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import sklearn

from olist_provenance import capture, digest
from ml_common.integrity import sha256_file
from ml_common.classification import fit_predict_binary
from compare_olist_promise_features import load_cases, make_model
from evaluate_olist_alert_budgets import calibration, top_budget
from evaluate_olist_windows import FEATURES, PURCHASE_GAP_DAYS, VALIDATION_MONTHS, evaluate, fold_boundaries, fold_indices
from compare_olist_cart_features import CART_FEATURES

EXPERIMENT = "olist-delivery-v2-actual-training"
MODELS = ("purchase_time_location", "purchase_time_plus_promise_provisional",
          "purchase_time_cart_promise_provisional")
SOURCE_FILES = ("olist_customers_dataset.csv", "olist_orders_dataset.csv",
                "olist_order_items_dataset.csv")
METRICS = ("average_precision", "roc_auc", "brier_score")
BUDGETS = (0.05, 0.10)



INPUT_COLUMNS = tuple(FEATURES) + tuple(CART_FEATURES) + ("promised_calendar_days",)


def selected_columns(estimator):
    """Return source columns in preprocessing order, before one-hot encoding."""
    prep = estimator.named_steps["preprocess"]
    if prep.remainder != "drop":
        raise ValueError("Unexpected preprocessing remainder")
    indices = [i for _, _, columns in prep.transformers for i in columns]
    if (not indices or any(type(i) is not int or not 0 <= i < len(INPUT_COLUMNS)
                           for i in indices) or len(set(indices)) != len(indices)):
        raise ValueError("Invalid feature selection")
    return [INPUT_COLUMNS[i] for i in indices]


def source_manifest(data_dir):
    files = {}
    for filename in SOURCE_FILES:
        path = Path(data_dir) / filename
        if not path.is_file():
            raise ValueError(f"Required Olist source missing: {path}")
        files[filename] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    return files


def configuration_fingerprint(manifest, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    # Preserve the historical duplicate key, including the full input schema.
    payload = {
        "manifest": manifest, "months": list(months), "gap_days": gap_days,
        "models": list(MODELS), "feature_order": list(FEATURES) + list(CART_FEATURES)
        + ["promised_calendar_days"], "version": "olist-mlflow-v2-actual-fit-1",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def prepare_folds(cases, months=VALIDATION_MONTHS, gap_days=PURCHASE_GAP_DAYS):
    if tuple(months) != VALIDATION_MONTHS or gap_days != PURCHASE_GAP_DAYS:
        raise ValueError("Five fixed development folds and 45-day gap required")
    folds = []
    for month in months:
        start, end, latest_purchase = fold_boundaries(month, gap_days)
        train, valid = fold_indices(cases, month, gap_days)
        if min(len(train), len(valid)) < 100:
            raise ValueError(f"Insufficient rows in {month}")
        if any(cases[i][1] >= start or cases[i][0] >= latest_purchase for i in train):
            raise ValueError(f"Outcome maturity or purchase gap violated in {month}")
        if any(not (start <= cases[i][0] < end) for i in valid):
            raise ValueError(f"Validation dates invalid in {month}")
        folds.append((month, train, valid, start, latest_purchase))
    return folds


@contextmanager
def training_guard(tracking_db):
    """Serialise cooperating Olist trainers sharing a local SQLite database.

    Hold a write reservation on a separate, permanent file. Never delete the
    file to release a lock. Closing the connection releases the reservation
    without blocking MLflow's own writes to the tracking database.
    """
    if not tracking_db.is_file():
        raise ValueError(f"Existing MLflow database not found: {tracking_db}")
    database = tracking_db.resolve(strict=True)
    lock = database.with_name(database.name + ".olist-lock.sqlite")
    if lock.is_symlink() or (lock.exists() and lock.samefile(database)):
        raise ValueError("Invalid Olist training lock path")
    try:
        with closing(sqlite3.connect(lock, timeout=0)) as guard:
            try:
                guard.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_BUSY:
                    raise ValueError("Olist training already in progress for this database") from exc
                raise
            yield
    except sqlite3.Error as exc:
        raise ValueError(f"Olist SQLite operation failed: {exc}") from exc


def train_and_record(data_dir, tracking_db, receipt_path, experiment=EXPERIMENT):
    with training_guard(tracking_db):
        return _train_locked(data_dir, tracking_db, receipt_path, experiment)


def _train_locked(data_dir, tracking_db, receipt_path, experiment):
    if receipt_path.exists():
        raise ValueError(f"Receipt exists; refusing duplicate run: {receipt_path}")
    manifest = source_manifest(data_dir)
    fingerprint = configuration_fingerprint(manifest)
    provenance = capture()
    provenance["data_manifest_sha256"] = digest(manifest)
    cases, eligibility = load_cases(data_dir)
    x = np.asarray([row[2] for row in cases], dtype=object)
    y = np.asarray([row[3] for row in cases], dtype=int)
    folds = prepare_folds(cases)
    for month, train, valid, _, _ in folds:
        if set(y[train]) != {0, 1} or set(y[valid]) != {0, 1}:
            raise ValueError(f"Both labels required for {month}")
    # Import MLflow only after data and bounds are validated.
    import mlflow
    from mlflow.tracking import MlflowClient

    uri = "sqlite:///" + tracking_db.resolve().as_posix()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    existing = client.get_experiment_by_name(experiment)
    if existing is not None:
        already = client.search_runs(
            [existing.experiment_id],
            filter_string=f"tags.configuration_sha256 = '{fingerprint}'",
            max_results=100,
        )
        if already:
            raise ValueError("Configuration and data fingerprints already logged; refusing duplicate")
    mlflow.set_experiment(experiment)
    run_ids = {}
    results = {}
    feature_map = {}
    evidence_hashes = {}
    for name in MODELS:
        columns = selected_columns(make_model(name))
        feature_map[name] = columns
        model_results = []
        with mlflow.start_run(run_name=f"actual_fit_{name}", tags={
            "origin": "actual_training",
            "study": "olist_retrospective_delivered_only",
            "cart_provenance_verified": "false",
            "promise_immutability_verified": "false",
            "untouched_test_claimed": "false",
            "configuration_sha256": fingerprint,
            "model_variant": name,
            "training_git_head": provenance["git_head"] or "unknown",
            "training_sources_state": provenance["training_sources_state"],
            "source_sha256": provenance["source_sha256"],
            "runtime_sha256": provenance["runtime_sha256"],
            "data_manifest_sha256": provenance["data_manifest_sha256"],
        }) as run:
            mlflow.log_params({
                "model": name,
                "purchase_gap_days": PURCHASE_GAP_DAYS,
                "validation_months": ",".join(VALIDATION_MONTHS),
                "pipeline": "LogisticRegression(max_iter=500); fold fitted preprocessing",
                "feature_columns": ",".join(columns),
                "python_version": platform.python_version(),
                "sklearn_version": sklearn.__version__,
                "numpy_version": np.__version__,
                "data_fingerprint": fingerprint,
            })
            for month, train, valid, start, latest_purchase in folds:
                estimator = make_model(name)
                if selected_columns(estimator) != columns:
                    raise ValueError("Feature selection changed between folds")
                p = fit_predict_binary(estimator, x[train], y[train], x[valid])
                metrics = evaluate(y[valid], p)
                cal = calibration(y[valid], p)
                alerts = {f"top_{int(b * 100)}_percent": top_budget(y[valid], p, b)
                          for b in BUDGETS}
                model_results.append({
                    "validation_month": month, "train_rows": len(train),
                    "train_late": int(y[train].sum()),
                    "validation_rows": len(valid), "validation_late": int(y[valid].sum()),
                    "training_label_cutoff_exclusive": start.isoformat(),
                    "training_purchase_cutoff_exclusive": latest_purchase.isoformat(),
                    "metrics": metrics, "calibration": cal, "alert_budgets": alerts,
                })
                prefix = f"fold_{month.replace('-', '_')}_"
                logs = {prefix + metric: float(metrics[metric]) for metric in METRICS}
                logs[prefix + "ece_10bins"] = cal["expected_calibration_error_10_bins"]
                logs[prefix + "training_rows"] = len(train)
                logs[prefix + "validation_rows"] = len(valid)
                for budget in BUDGETS:
                    bkey = f"top_{int(budget * 100)}_percent"
                    for metric in ("precision", "recall", "lift_vs_prevalence"):
                        logs[prefix + bkey + "_" + metric] = alerts[bkey][metric]
                mlflow.log_metrics(logs)
            means = {
                metric: round(float(np.mean([f["metrics"][metric] for f in model_results])), 6)
                for metric in METRICS
            }
            means["ece_10bins"] = round(float(np.mean([
                f["calibration"]["expected_calibration_error_10_bins"]
                for f in model_results
            ])), 6)
            for budget in BUDGETS:
                bkey = f"top_{int(budget * 100)}_percent"
                for metric in ("precision", "recall", "lift_vs_prevalence"):
                    means[bkey + "_" + metric] = round(float(np.mean([
                        f["alert_budgets"][bkey][metric] for f in model_results
                    ])), 6)
            mlflow.log_metrics({"mean_" + k: v for k, v in means.items()})
            # Write aggregate-only metadata; no feature rows, predictions or identities.
            evidence = {
                "status": "OLIST_V2_ACTUAL_FIT_DEVELOPMENT",
                "model": name, "fingerprint": fingerprint,
                "source_files": manifest, "eligibility": dict(sorted(eligibility.items())),
                "provenance": provenance,
                "feature_order": columns,
                "input_schema": list(INPUT_COLUMNS),
                "validation_months": list(VALIDATION_MONTHS),
                "purchase_gap_days": PURCHASE_GAP_DAYS,
                "folds": model_results,
                "unweighted_fold_mean": means,
                "limitations": [
                    "Training occurs inside this MLflow run; one estimator is fitted per fold.",
                    "Model artifacts and raw records are deliberately not logged.",
                    "Cart and archived promise feature histories are unverified.",
                    "Historical delivered-only orders are selected retrospectively.",
                    "The previously examined June-August 2018 period is excluded.",
                    "Large month-level calibration errors remain; no deployment claim.",
                ],
            }
            mlflow.log_dict(evidence, "development_evidence.json")
            evidence_hashes[name] = digest(evidence)
            mlflow.set_tag("evidence_sha256", evidence_hashes[name])
            run_ids[name] = run.info.run_id
            results[name] = means
    receipt = {
        "status": "OLIST_V2_ACTUAL_TRAINING_LOGGED",
        "experiment": experiment,
        "tracking_uri": uri,
        "configuration_sha256": fingerprint,
        "source_manifest": manifest,
        "validation_months": list(VALIDATION_MONTHS),
        "purchase_gap_days": PURCHASE_GAP_DAYS,
        "run_ids": run_ids,
        "feature_columns_by_model": feature_map,
        "evidence_sha256": evidence_hashes,
        "provenance": provenance,
        "means": results,
        "limitations": "Historical development only; no model or data rows logged.",
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x", encoding="utf-8") as out:
        json.dump(receipt, out, indent=2)
        out.write("\n")
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("local_data/olist_raw"))
    p.add_argument("--tracking-db", type=Path, default=Path("local_data/mlflow.db"))
    p.add_argument("--receipt", type=Path, default=Path("local_data/olist_v2_mlflow_training_receipt.json"))
    p.add_argument("--experiment", default=EXPERIMENT)
    args = p.parse_args()
    try:
        result = train_and_record(args.data_dir, args.tracking_db,
                                  args.receipt, args.experiment)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        p.exit(1, f"Olist v2 training refused: {exc}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
