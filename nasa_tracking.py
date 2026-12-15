"""Import verified NASA development evidence into a dedicated local MLflow store."""

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path
from zipfile import ZipFile

from nasa_benchmark import COUNTS, PREDICTIONS, SCORES
from nasa_model import verification_receipt

ENDPOINT_SHA256 = "3e9ec233f26561e5936ffda33c49feae5e64109c7c44961eb9f1906bf9f7175c"
EXPERIMENT = "nasa-rul-frozen-endpoint"
RECEIPT = "tracking_receipt.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def evidence(bundle, endpoint, verification, pin):
    """Check hashes without deserializing the model or accessing test labels."""
    raw = Path(endpoint).read_bytes()
    if digest(raw) != ENDPOINT_SHA256:
        raise ValueError("Endpoint archive checksum mismatch")
    with ZipFile(io.BytesIO(raw)) as archive:
        if digest(archive.read("predictions.csv")) != PREDICTIONS:
            raise ValueError("Prediction checksum mismatch")
        scores = json.loads(archive.read("first_score.json"))
        for key in ("utc", "lock_sha256", "score_sha256"):
            del scores[key]
        if digest(encode(scores)) != SCORES:
            raise ValueError("Archived evaluation checksum mismatch")
        split_sha = digest(archive.read("split.json"))
    receipt = json.loads(Path(verification).read_bytes())
    expected = verification_receipt(bundle, pin, PREDICTIONS)
    if receipt != expected:
        raise ValueError("Verification receipt mismatch")
    return dict(schema="nasa-tracking-evidence-v1", verification=receipt,
                endpoint_archive_sha256=ENDPOINT_SHA256, split_sha256=split_sha,
                evaluation_sha256=SCORES, scores=scores,
                evidence_scope="historical simulation benchmark and local saved-model replay")


def params_metrics(report):
    proof = report["verification"]
    params = {key: str(proof[key]) for key in
              ("source_sha256", "metadata_sha256", "model_sha256", "prediction_sha256", "endpoints")}
    params.update(endpoint_archive_sha256=report["endpoint_archive_sha256"],
                  split_sha256=report["split_sha256"], evaluation_sha256=report["evaluation_sha256"],
                  evaluation_scope="historical_replay", evidence_sha256=digest(encode(report)))
    metrics = {}
    headline = report["scores"]["headline"]
    for name in ("baseline", "model"):
        for metric in ("mae", "rmse", "over20", "double"):
            metrics[f"{name}_{metric}"] = headline[name][metric]
    metrics.update(mae_difference=headline["diff"], mae_difference_ci_low=headline["ci"][0],
                   mae_difference_ci_high=headline["ci"][1])
    for name in COUNTS:
        record = report["scores"]["sets"][name]
        for model in ("baseline", "model"):
            metrics[f"{name}_{model}_mae"] = record[model]["mae"]
        for interval in ("base", "raw", "wide"):
            for metric in ("coverage", "below", "above", "width", "score"):
                metrics[f"{name}_{interval}_{metric}"] = record["intervals"][interval][metric]
    return params, metrics


def client_for(directory):
    from mlflow.tracking import MlflowClient

    uri = "sqlite:///" + (Path(directory).resolve() / "mlflow.db").as_posix()
    return MlflowClient(tracking_uri=uri)


def record(directory, report):
    """One immutable import directory. A failed import is preserved for review."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    client = client_for(directory)
    experiment = client.create_experiment(EXPERIMENT, artifact_location=(directory / "artifacts").as_uri())
    run_id = client.create_run(experiment, tags={"mlflow.runName": "frozen-endpoint-replay",
                                                   "evaluation_scope": "historical"}).info.run_id
    params, metrics = params_metrics(report)
    try:
        for key, value in params.items():
            client.log_param(run_id, key, value)
        for key, value in metrics.items():
            client.log_metric(run_id, key, value)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.json"
            path.write_bytes(encode(report))
            client.log_artifact(run_id, str(path))
        client.set_terminated(run_id, status="FINISHED")
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    receipt = dict(run_id=run_id, evidence_sha256=params["evidence_sha256"])
    with (directory / RECEIPT).open("x", encoding="utf-8") as output:
        json.dump(receipt, output, sort_keys=True, indent=2)
    return run_id


def verify(directory, report):
    """Compare finished run parameters, metrics and summary artifact with trusted inputs."""
    directory = Path(directory)
    if not (directory / "mlflow.db").is_file():
        raise ValueError("Tracking database missing")
    receipt = json.loads((directory / RECEIPT).read_bytes())
    params, metrics = params_metrics(report)
    if receipt["evidence_sha256"] != params["evidence_sha256"]:
        raise ValueError("Tracking receipt mismatch")
    client = client_for(directory)
    run_id = receipt["run_id"]
    run = client.get_run(run_id)
    experiment = client.get_experiment(run.info.experiment_id)
    if (experiment.name != EXPERIMENT or run.info.status != "FINISHED"
            or run.info.lifecycle_stage != "active"):
        raise ValueError("Unexpected experiment or run state")
    if run.data.params != params or run.data.metrics != metrics:
        raise ValueError("MLflow parameters or metrics mismatch")
    files = client.list_artifacts(run_id)
    if len(files) != 1 or files[0].path != "evidence.json" or files[0].is_dir:
        raise ValueError("Unexpected MLflow artifacts")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(client.download_artifacts(run_id, "evidence.json", temp))
        if path.read_bytes() != encode(report):
            raise ValueError("MLflow evidence artifact mismatch")
    return run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("record", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("endpoint", type=Path)
    parser.add_argument("verification", type=Path)
    parser.add_argument("--metadata-sha256", required=True)
    args = parser.parse_args()
    report = evidence(args.bundle, args.endpoint, args.verification, args.metadata_sha256)
    if args.command == "record":
        print("Run ID", record(args.directory, report))
    print("Verified run", verify(args.directory, report))
    print("NASA_TRACKING_PASS | historical evidence matched | no model loading or refit")
