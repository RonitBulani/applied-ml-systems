"""Compare a local Olist receipt, MLflow snapshot and experiment artifact directory.

Pass the directory containing the run ID folders. No remote artifact access.
Checksums detect disagreement, not coordinated edits to every copy. Run while
training is idle. Never use this report alone to authorise a retry.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sqlite3

import numpy as np

from audit_olist_runs import classify, inventory
from olist_provenance import digest
from train_olist_mlflow_v2 import (
    BUDGETS, EXPERIMENT, INPUT_COLUMNS, METRICS, MODELS, PURCHASE_GAP_DAYS,
    VALIDATION_MONTHS, configuration_fingerprint, make_model, selected_columns,
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def expected_metrics(evidence):
    folds = evidence["folds"]
    require([f["validation_month"] for f in folds] == list(VALIDATION_MONTHS), "fold order")
    result, series = {}, {}
    for fold in folds:
        values = {key: fold["metrics"][key] for key in METRICS}
        values["ece_10bins"] = fold["calibration"]["expected_calibration_error_10_bins"]
        for budget in BUDGETS:
            key = f"top_{int(100 * budget)}_percent"
            for metric in ("precision", "recall", "lift_vs_prevalence"):
                values[key + "_" + metric] = fold["alert_budgets"][key][metric]
        for key, value in values.items():
            series.setdefault(key, []).append(value)
        values.update(training_rows=fold["train_rows"], validation_rows=fold["validation_rows"])
        prefix = "fold_" + fold["validation_month"].replace("-", "_") + "_"
        for key, value in values.items():
            require(type(value) in (int, float) and math.isfinite(value), "invalid metric")
            result[prefix + key] = value
    means = {key: round(float(np.mean(values)), 6) for key, values in series.items()}
    require(means == evidence["unweighted_fold_mean"], "fold means")
    result.update({"mean_" + key: value for key, value in means.items()})
    return result


def artifact_path(root, run_id):
    require(re.fullmatch("[0-9a-f]{32}", run_id), "invalid run ID")
    path = root / run_id / "artifacts" / "development_evidence.json"
    require(path.resolve() == path, "redirected artifact path")
    return path


def verify(database, receipt, root, fingerprint, experiment=EXPERIMENT):
    stage, rows = inventory(database, experiment, fingerprint, details=True)
    state = classify(stage, rows)
    require(state == "FINISHED_SET", state)
    record = json.loads(receipt.read_text(encoding="utf-8-sig"))
    require(record["status"] == "OLIST_V2_ACTUAL_TRAINING_LOGGED"
            and record["experiment"] == experiment
            and record["configuration_sha256"] == fingerprint
            and record["run_ids"] == {r["model"]: r["id"] for r in rows}, "receipt identity")
    require(configuration_fingerprint(record["source_manifest"]) == fingerprint, "manifest")
    if "evidence_sha256" not in record and all("evidence_sha256" not in r["tags"] for r in rows):
        return "UNVERIFIED_NO_EVIDENCE_DIGEST"
    for key in ("means", "feature_columns_by_model", "evidence_sha256"):
        require(set(record[key]) == set(MODELS), key)
    root = root.resolve(strict=True)
    meta = record["provenance"]
    require(digest(meta["runtime"]) == meta["runtime_sha256"]
            and digest(meta["file_sha256"]) == meta["source_sha256"]
            and digest(record["source_manifest"]) == meta["data_manifest_sha256"], "provenance")
    for row in rows:
        name, tags = row["model"], row["tags"]
        path = artifact_path(root, row["id"])
        evidence = json.loads(path.read_text(encoding="utf-8"))
        require(digest(evidence) == tags["evidence_sha256"] == record["evidence_sha256"][name],
                "evidence digest")
        require(evidence["model"] == name and evidence["fingerprint"] == fingerprint
                and evidence["source_files"] == record["source_manifest"]
                and evidence["provenance"] == meta, "artifact identity")
        for key in ("runtime_sha256", "source_sha256", "data_manifest_sha256", "training_sources_state"):
            require(tags[key] == meta[key], key)
        require(tags["training_git_head"] == (meta["git_head"] or "unknown"), "revision")
        params = row["params"]
        columns = selected_columns(make_model(name))
        require(evidence["feature_order"] == record["feature_columns_by_model"][name] == columns
                and params["feature_columns"] == ",".join(columns)
                and evidence["input_schema"] == list(INPUT_COLUMNS), "features")
        require(record["validation_months"] == evidence["validation_months"] == list(VALIDATION_MONTHS)
                and record["purchase_gap_days"] == evidence["purchase_gap_days"] == PURCHASE_GAP_DAYS
                and params["validation_months"] == ",".join(VALIDATION_MONTHS)
                and params["purchase_gap_days"] == str(PURCHASE_GAP_DAYS)
                and params["data_fingerprint"] == fingerprint, "configuration")
        require(record["means"][name] == evidence["unweighted_fold_mean"], "receipt means")
        require(expected_metrics(evidence) == row["latest_metrics"], "MLflow metrics")
    return "EVIDENCE_MATCH"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "receipt", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--experiment", default=EXPERIMENT)
    try:
        state = verify(**vars(parser.parse_args()))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, sqlite3.Error) as exc:
        raise SystemExit(f"REVIEW_REQUIRED: {exc}") from exc
    print(state)
    if state != "EVIDENCE_MATCH":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
