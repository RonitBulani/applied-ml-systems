"""Exercise Olist tracking and recovery with synthetic orders in a temporary directory."""

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def run_trial(root):
    sys.path.insert(0, str(root))
    import mlflow
    from mlflow.tracking import MlflowClient

    import train_olist_mlflow_v2 as trainer_module

    d = Path.cwd()
    customers, orders, items = [
        p.open("w", encoding="utf8") for p in map(Path, trainer_module.SOURCE_FILES)
    ]
    with customers, orders, items:
        print("customer_id,customer_state", file=customers)
        print(
            "order_id,customer_id,order_status,order_purchase_timestamp,order_delivered_customer_date,order_estimated_delivery_date",
            file=orders,
        )
        print("order_id,seller_id,price,freight_value", file=items)
        for month in ("2017-05", *trainer_module.VALIDATION_MONTHS):
            for i in range(120):
                key = f"{month}-{i}"
                t = datetime.fromisoformat(month + "-01") + timedelta(hours=i)
                due = t + timedelta(days=7 + i % 5)
                actual = due + timedelta(days=2 if i % 4 == 0 else -1)
                print(key, ["SP", "RJ", "BA"][i % 3], sep=",", file=customers)
                print(key, key, "delivered", t, actual, due, sep=",", file=orders)
                print(key, "seller", 10 + i % 11, 2 + i % 7, sep=",", file=items)
    db = d / "trial.sqlite"
    db.touch()
    uri = "sqlite:///" + db.as_posix()
    mlflow.set_tracking_uri(uri)
    c = MlflowClient(tracking_uri=uri)

    import hashlib
    from unittest.mock import patch

    from audit_olist_runs import audit

    fingerprint = trainer_module.configuration_fingerprint(
        trainer_module.source_manifest(d)
    )
    path = d / "receipt.json"
    from recover_olist_receipt import recover

    target = d / "receipt.json.recovery.json"

    def attempt(name="full", write=True, database=None):
        database = database or db
        before = hashlib.sha256(database.read_bytes()).digest()
        saved = path.read_bytes() if path.exists() else None
        try:
            return recover(database, path, d / name, fingerprint, name, write)
        finally:
            check(
                before == hashlib.sha256(database.read_bytes()).digest(),
                "database changed",
            )
            check(
                saved == (path.read_bytes() if path.exists() else None),
                "receipt changed",
            )

    def expect_block(name, state, identity=None, database=None):
        if identity is not None:
            result = audit(db, path, fingerprint, name)
            check(
                (result["run_state"], result["receipt_identity"]) == (state, identity),
                "inventory mismatch",
            )
        try:
            attempt(name, database=database)
        except (ValueError, FileExistsError, FileNotFoundError) as exc:
            check(state in str(exc), str(exc))
            check(not target.exists(), "unexpected candidate")
            print("BLOCKED", state)
        else:
            raise RuntimeError("unsafe recovery")

    expect_block("absent", "EXPERIMENT_MISSING", "MISSING")
    for name in ("partial", "full", "failed"):
        c.create_experiment(name, artifact_location=(d / name).as_uri())
    expect_block("partial", "NO_MATCHING_TAGS", "MISSING")
    original = mlflow.start_run

    def interrupted(*args, **kwargs):
        if kwargs["tags"]["model_variant"] == trainer_module.MODELS[1]:
            raise InterruptedError("simulated interruption")
        return original(*args, **kwargs)

    with patch.object(mlflow, "start_run", interrupted):
        try:
            trainer_module.train_and_record(d, db, path, "partial")
        except InterruptedError:
            pass
    expect_block("partial", "PARTIAL_SET", "MISSING")
    with patch.object(mlflow, "log_dict", side_effect=OSError("injected failure")):
        try:
            trainer_module.train_and_record(d, db, path, "failed")
        except OSError:
            pass
    expect_block("failed", "UNFINISHED_RUN", "MISSING")
    trainer = root / "train_olist_mlflow_v2.py"
    name = "full"
    from verify_olist_evidence import verify

    start = mlflow.start_run
    attempts = []

    def compete(*args, **kwargs):
        if not attempts:
            # First writer has checked for duplicates but has yet to create a run.
            second = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(trainer),
                    "--tracking-db",
                    str(db),
                    "--data-dir",
                    str(d),
                    "--experiment",
                    name,
                    "--receipt",
                    str(d / "second.json"),
                ],
                capture_output=True,
                text=True,
                timeout=90,
            )
            check(
                second.returncode == 1 and "already in progress" in second.stderr,
                "Second process did not see guard: " + second.stderr[-350:],
            )
            check(not (d / "second.json").exists(), "unexpected receipt")
            attempts.append("blocked")
        return start(*args, **kwargs)

    with patch.object(mlflow, "start_run", compete):
        record = trainer_module.train_and_record(d, db, path, name)
    check(attempts == ["blocked"], "competition not exercised")
    check(
        verify(db, path, d / name, fingerprint, name) == "EVIDENCE_MATCH",
        "invalid evidence",
    )
    try:
        trainer_module.train_and_record(d, db, d / "retry.json", name)
    except ValueError as exc:
        check("already logged" in str(exc), "unexpected retry response")
    else:
        raise RuntimeError("duplicate training allowed")
    runs = c.search_runs([c.get_experiment_by_name(name).experiment_id])
    check(
        len(runs) == 3 and all(r.info.status == "FINISHED" for r in runs),
        "partial or extra runs",
    )
    print("SECOND_WRITER_BLOCKED | EVIDENCE_MATCH | RETRY_BLOCKED")
    expect_block("full", "Audit", None)
    path.unlink()
    preview = attempt(write=False)
    check(
        not target.exists() and preview["proposed_receipt"] == record, "preview failed"
    )
    attempt()
    check(json.loads(target.read_bytes()) == preview, "candidate mismatch")
    saved = target.read_bytes()
    try:
        attempt()
    except FileExistsError:
        check(target.read_bytes() == saved, "overwritten")
    else:
        raise RuntimeError("published twice")
    target.unlink()
    path.write_bytes(b"{")
    attempt()
    check(
        json.loads(target.read_bytes())["proposed_receipt"] == record,
        "corrupt recovery",
    )
    target.unlink()
    print("PREVIEW_MATCH | MISSING_RECOVERED | MALFORMED_PRESERVED | OVERWRITE_BLOCKED")
    path.write_text('{"run_ids":{}}')
    expect_block("full", "Audit", None)
    path.unlink()
    with trainer_module.training_guard(db):
        expect_block("full", "already in progress", None)
    rid = record["run_ids"][trainer_module.MODELS[0]]
    artifact = d / "full" / rid / "artifacts" / "development_evidence.json"
    original = artifact.read_bytes()
    artifact.unlink()
    expect_block("full", "development_evidence.json", None)
    artifact.write_bytes(original)
    data = json.loads(original)
    data["folds"].pop()
    artifact.write_text(json.dumps(data))
    expect_block("full", "evidence digest", None)
    artifact.write_bytes(original)
    import sqlite3
    from contextlib import closing

    for reason, statement in [
        (
            "MLflow metrics",
            "UPDATE latest_metrics SET value=value+1 WHERE run_uuid=? AND key='mean_average_precision'",
        ),
        (
            "missing evidence digest",
            "DELETE FROM tags WHERE run_uuid=? AND key='evidence_sha256'",
        ),
    ]:
        copy = d / (reason + ".sqlite")
        with (
            closing(sqlite3.connect(db)) as source,
            closing(sqlite3.connect(copy)) as dest,
        ):
            source.backup(dest)
            with dest:
                check(dest.execute(statement, (rid,)).rowcount == 1, "injection failed")
        expect_block("full", reason, database=copy)
    check(attempt(write=False) == preview, "original trial no longer matches")
    eid = c.get_experiment_by_name("full").experiment_id
    extra = c.create_run(
        eid,
        tags={
            "configuration_sha256": fingerprint,
            "model_variant": trainer_module.MODELS[0],
        },
    )
    expect_block("full", "DUPLICATE_VARIANT", "MISSING")
    c.set_terminated(extra.info.run_id)
    c.delete_run(extra.info.run_id)
    expect_block("full", "INACTIVE_RUN", "MISSING")
    print("RECOVERY_TRIAL_PASS")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with tempfile.TemporaryDirectory(prefix="olruns_") as tmp:
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.upper().startswith("MLFLOW_")
            }
            env.update(MLFLOW_DISABLE_TELEMETRY="true", MLFLOW_DISABLE_AGENT_HINT="1")
            subprocess.run(
                [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--child"],
                cwd=tmp,
                env=env,
                check=True,
            )
        print("TEMP_CLEANUP_PASS")
    elif len(sys.argv) == 2:
        # The parent owns the temporary directory so Windows releases SQLite handles first.
        root = Path(__file__).resolve().parents[1]
        check(
            sys.argv[1] == "--child"
            and Path.cwd().name.startswith("olruns_")
            and not any(Path.cwd().iterdir()),
            "Expected an empty temporary folder",
        )
        run_trial(root)
    else:
        raise SystemExit("Run without arguments")
