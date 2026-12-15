"""Read-only Olist run inventory for a trusted local MLflow SQLite database.

Use the configuration SHA-256 from the training record. A match only covers
run identities and states. Review metrics and artifacts separately. No result
authorises a retry. The report is a snapshot and cannot lock out another writer.
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from train_olist_mlflow_v2 import EXPERIMENT, MODELS


def inventory(database, experiment, fingerprint, *, details=False):
    if not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("Expected a lowercase configuration SHA-256")
    uri = database.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        entry = db.execute(
            "SELECT experiment_id, lifecycle_stage FROM experiments WHERE name=?",
            (experiment,),
        ).fetchone()
        if entry is None:
            return "EXPERIMENT_MISSING", []
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT r.run_uuid AS id, r.status, r.lifecycle_stage AS lifecycle,
                   v.value AS model, o.value AS origin, p.value AS parameter
            FROM runs r
            JOIN tags t ON t.run_uuid=r.run_uuid AND t.key='configuration_sha256'
            LEFT JOIN tags v ON v.run_uuid=r.run_uuid AND v.key='model_variant'
            LEFT JOIN tags o ON o.run_uuid=r.run_uuid AND o.key='origin'
            LEFT JOIN params p ON p.run_uuid=r.run_uuid AND p.key='model'
            WHERE r.experiment_id=? AND t.value=?
            ORDER BY r.run_uuid
        """, (entry[0], fingerprint))
        result = [dict(row) for row in rows]
        if details:
            for row in result:
                for table in ("params", "tags", "latest_metrics"):
                    pairs = db.execute(f"SELECT key, value FROM {table} WHERE run_uuid=?",
                                       (row["id"],)).fetchall()
                    row[table] = {k: v for k, v in pairs}
                if db.execute("SELECT 1 FROM latest_metrics WHERE run_uuid=? AND is_nan=1",
                              (row["id"],)).fetchone():
                    raise ValueError("Non-finite MLflow metric")
        return entry[1], result


def classify(stage, rows):
    if stage != "active":
        return "EXPERIMENT_MISSING" if stage == "EXPERIMENT_MISSING" else "EXPERIMENT_INACTIVE"
    if not rows:
        return "NO_MATCHING_TAGS"
    if any(r["lifecycle"] != "active" for r in rows):
        return "INACTIVE_RUN"
    names = [r["model"] for r in rows]
    if len(names) != len(set(names)):
        return "DUPLICATE_VARIANT"
    if any(r["status"] != "FINISHED" for r in rows):
        return "UNFINISHED_RUN"
    if any(r["origin"] != "actual_training" or r["model"] not in MODELS
           or r["parameter"] != r["model"] for r in rows):
        return "METADATA_CONFLICT"
    return "FINISHED_SET" if set(names) == set(MODELS) else "PARTIAL_SET"


def audit(database, receipt, fingerprint, experiment=EXPERIMENT):
    stage, rows = inventory(database, experiment, fingerprint)
    state = classify(stage, rows)
    identity = "NOT_CHECKED"
    try:
        record = json.loads(receipt.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        identity = "MISSING"
    except (UnicodeError, json.JSONDecodeError):
        identity = "INVALID"
    else:
        if not isinstance(record, dict) or not isinstance(record.get("run_ids"), dict):
            identity = "INVALID"
        elif state == "FINISHED_SET":
            match = (record.get("status") == "OLIST_V2_ACTUAL_TRAINING_LOGGED"
                     and record.get("configuration_sha256") == fingerprint
                     and record.get("experiment") == experiment
                     and record["run_ids"] == {r["model"]: r["id"] for r in rows})
            identity = "MATCH" if match else "CONFLICT"
    return {"run_state": state, "receipt_identity": identity, "runs": rows,
            "missing_variants": sorted(set(MODELS) - {r["model"] for r in rows})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--experiment", default=EXPERIMENT)
    args = parser.parse_args()
    result = audit(**vars(args))
    print(json.dumps(result, indent=2))
    if result["receipt_identity"] != "MATCH":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
