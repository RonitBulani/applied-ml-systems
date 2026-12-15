"""Preview a receipt reconstructed from complete local Olist evidence.

Use --write-candidate to publish a separate review file beside the receipt.
The original is never replaced. Use a trusted local filesystem with hard links
and keep other writers idle. This command never starts or resumes training.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

from audit_olist_runs import classify, inventory
from train_olist_mlflow_v2 import EXPERIMENT, training_guard
from verify_olist_evidence import artifact_path, require, verify


def original_state(path):
    require(not path.is_symlink(), "receipt symlink")
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return "missing", None
    try:
        json.loads(raw.decode("utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError):
        return "unreadable_json", hashlib.sha256(raw).hexdigest()
    raise ValueError("Receipt contains valid JSON. Audit it separately before recovery.")


def reconstruct(database, root, fingerprint, experiment):
    stage, rows = inventory(database, experiment, fingerprint, details=True)
    state = classify(stage, rows)
    require(state == "FINISHED_SET", state)
    root = root.resolve(strict=True)
    evidence = {}
    for row in rows:
        require(row["tags"].get("evidence_sha256"), "missing evidence digest")
        path = artifact_path(root, row["id"])
        item = json.loads(path.read_text(encoding="utf-8"))
        require(item["status"] == "OLIST_V2_ACTUAL_FIT_DEVELOPMENT", "artifact status")
        evidence[row["model"]] = item
    first = next(iter(evidence.values()))
    return {
        "status": "OLIST_V2_ACTUAL_TRAINING_LOGGED",
        "experiment": experiment,
        "tracking_uri": "sqlite:///" + database.resolve().as_posix(),
        "configuration_sha256": fingerprint,
        "source_manifest": first["source_files"],
        "validation_months": first["validation_months"],
        "purchase_gap_days": first["purchase_gap_days"],
        "run_ids": {r["model"]: r["id"] for r in rows},
        "feature_columns_by_model": {k: v["feature_order"] for k, v in evidence.items()},
        "evidence_sha256": {r["model"]: r["tags"]["evidence_sha256"] for r in rows},
        "provenance": first["provenance"],
        "means": {k: v["unweighted_fold_mean"] for k, v in evidence.items()},
        "limitations": "Historical development only; no model or data rows logged.",
    }


def publish(path, candidate):
    # Linking a complete file fails if another process already created the target.
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        source = Path(folder) / "candidate.json"
        with source.open("x", encoding="utf-8") as stream:
            json.dump(candidate, stream, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(source, path)


def recover(database, receipt, root, fingerprint, experiment=EXPERIMENT, write_candidate=False):
    target = receipt.with_name(receipt.name + ".recovery.json")
    with training_guard(database):
        initial = original_state(receipt)
        record = reconstruct(database, root, fingerprint, experiment)
        with tempfile.TemporaryDirectory() as folder:
            draft = Path(folder) / "draft.json"
            draft.write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
            require(verify(database, draft, root, fingerprint, experiment) == "EVIDENCE_MATCH",
                    "unverified evidence")
        candidate = {"status": "REVIEW_REQUIRED", "original_state": initial[0],
                     "original_sha256": initial[1], "proposed_receipt": record}
        require(original_state(receipt) == initial, "receipt changed during review")
        if write_candidate:
            publish(target, candidate)
        return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "receipt", "root"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--write-candidate", action="store_true")
    args = parser.parse_args()
    try:
        result = recover(**vars(args))
    except (OSError, ValueError, KeyError, TypeError, OverflowError, sqlite3.Error) as exc:
        raise SystemExit(f"Recovery refused: {exc}") from exc
    print("Candidate written" if args.write_candidate else "Preview only")
    print(result["status"], result["original_state"], result["proposed_receipt"]["run_ids"])


if __name__ == "__main__":
    main()
