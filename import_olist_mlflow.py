"""Retrospectively import Olist development comparison evidence into local MLflow.

No fitting or test scoring is performed. One run per model; fold metrics and
the aggregate report are logged. A local receipt prevents accidental reruns.
"""
import argparse
import hashlib
import json
from pathlib import Path

EXPECTED_STATUS = "OLIST_FIXED_NONLINEAR_DEVELOPMENT_COMPARISON"
METRICS = ("average_precision", "roc_auc", "brier_score")
MODELS = ("constant", "purchase_time_location", "plus_all_cart", "cart_hist_gradient_boosting")


def digest(path):
    hash_value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hash_value.update(block)
    return hash_value.hexdigest()


def validate(report):
    if report.get("status") != EXPECTED_STATUS:
        raise ValueError("Expected fixed nonlinear Olist development report")
    months = report.get("validation_months")
    if months != ["2017-09", "2017-11", "2018-01", "2018-03", "2018-05"]:
        raise ValueError("Unexpected development months")
    if report.get("purchase_gap_days") != 45:
        raise ValueError("Unexpected purchase gap")
    means, folds = report.get("unweighted_fold_mean"), report.get("folds")
    if not isinstance(means, dict) or not isinstance(folds, list) or len(folds) != len(months):
        raise ValueError("Missing summary or incomplete folds")
    if [fold.get("validation_month") for fold in folds] != months:
        raise ValueError("Fold order differs from development months")
    for name in MODELS:
        if name not in means:
            raise ValueError(f"Missing summary for {name}")
        for metric in METRICS:
            if not isinstance(means[name].get(metric), (int, float)):
                raise ValueError(f"Missing {metric} for {name}")
        for fold in folds:
            if name not in fold.get("models", {}):
                raise ValueError(f"Missing {name} in {fold['validation_month']}")
            if not all(isinstance(fold["models"][name].get(metric), (int, float))
                       for metric in METRICS):
                raise ValueError(f"Missing metrics for {name} in fold")
    return means, folds


def import_report(report_path, tracking_db, receipt_path, experiment):
    if receipt_path.exists():
        raise ValueError(f"Existing receipt prevents duplicate import: {receipt_path}")
    if not tracking_db.exists():
        raise ValueError(f"MLflow database not found: {tracking_db}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    means, folds = validate(report)
    report_hash = digest(report_path)
    import mlflow

    # Absolute SQLite URL independent of PowerShell's current directory.
    uri = "sqlite:///" + tracking_db.resolve().as_posix()
    mlflow.set_tracking_uri(uri)
    client = mlflow.tracking.MlflowClient()
    experiment_info = client.get_experiment_by_name(experiment)
    if experiment_info is not None:
        matching = client.search_runs(
            [experiment_info.experiment_id],
            filter_string=f"tags.report_sha256 = '{report_hash}'",
            max_results=100,
        )
        if matching:
            raise ValueError("Report hash is already present in MLflow; refusing duplicate import")
    mlflow.set_experiment(experiment)
    ids = {}
    for name in MODELS:
        with mlflow.start_run(run_name=f"retrospective_olist_{name}", tags={
            "origin": "retrospective_import",
            "source_report": "olist_nonlinear_comparison",
            "report_sha256": report_hash,
            "scope": "historical_delivered_order_development_only",
            "final_test_used": "false",
            "cart_provenance_verified": "false",
            "model_name": name,
        }) as active:
            mlflow.log_params({
                "model_family": "constant" if name == "constant" else
                                "hist_gradient_boosting" if name == "cart_hist_gradient_boosting" else
                                "logistic_regression",
                "purchase_gap_days": 45,
                "validation_months": ",".join(report["validation_months"]),
                "dataset": "olist_brazilian_ecommerce_2016_2018",
            })
            mlflow.log_metrics({f"mean_{metric}": float(means[name][metric])
                                for metric in METRICS})
            for fold in folds:
                key = fold["validation_month"].replace("-", "_")
                metrics = fold["models"][name]
                mlflow.log_metrics({f"fold_{key}_{m}": float(metrics[m])
                                    for m in METRICS})
            mlflow.log_artifact(str(report_path), artifact_path="source_report")
            ids[name] = active.info.run_id

    receipt = {
        "status": "OLIST_MLFLOW_RETROSPECTIVE_IMPORT_COMPLETED",
        "report_sha256": report_hash,
        "tracking_uri": uri,
        "experiment": experiment,
        "run_ids": ids,
        "note": "Prior completed comparison imported; no models trained or evaluated here.",
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("local_data/olist_nonlinear_comparison.json"))
    parser.add_argument("--tracking-db", type=Path, default=Path("local_data/mlflow.db"))
    parser.add_argument("--receipt", type=Path, default=Path("local_data/olist_mlflow_import_receipt.json"))
    parser.add_argument("--experiment", default="olist-delivery-development")
    args = parser.parse_args()
    try:
        receipt = import_report(args.report, args.tracking_db, args.receipt, args.experiment)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"Olist MLflow import refused: {exc}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
