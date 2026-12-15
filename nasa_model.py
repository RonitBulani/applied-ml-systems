"""Save and use development C-MAPSS models with verified artifact bytes."""

import argparse
import csv
import hashlib
import io
import json
import platform
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from nasa_benchmark import (COUNTS, HEADER, PREDICTIONS, baseline, check_runtime,
                            fit_estimators, predict_estimators, widening)
from nasa_cmapss import ARCHIVE_SHA256, load_training, parse_training
from nasa_features import Centers, features, prepare

SCHEMA = "nasa-rul-development-v1"
MODEL_NAME = "model.joblib"
METADATA_NAME = "metadata.json"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def runtime():
    return dict(python=platform.python_version(), os=platform.system(),
                machine=platform.machine(), packages={
                    name: version(name) for name in
                    ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl")})


def train_bundle(archive_path, destination):
    check_runtime()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    fitted = {}
    with threadpool_limits(limits=1):
        for name, training in load_training(archive_path):
            centers, ids, x, y, fit = prepare(training)
            models = fit_estimators(x[fit], y[fit])
            _, low, high = predict_estimators(models, x[~fit])
            delta = widening(ids[~fit], y[~fit], low, high)
            lengths = np.array([len(training[i - 1].readings) for i in np.unique(ids[fit])])
            fitted[name] = dict(centers=centers.values, lengths=lengths,
                                delta=delta, estimators=models)
    with (destination / MODEL_NAME).open("xb") as output:
        joblib.dump(fitted, output)
    metadata = dict(schema=SCHEMA, source_sha256=ARCHIVE_SHA256,
                    model_sha256=digest((destination / MODEL_NAME).read_bytes()),
                    runtime=runtime(), subsets={
                        key: dict(fit_count=len(value["lengths"]), delta=value["delta"])
                        for key, value in fitted.items()})
    raw = json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False).encode()
    with (destination / METADATA_NAME).open("xb") as output:
        output.write(raw)
    return digest(raw)


def load_bundle(directory, expected_metadata_sha256):
    """Load only locally trusted artifacts pinned by an independently held digest."""
    directory = Path(directory)
    metadata_raw = (directory / METADATA_NAME).read_bytes()
    if digest(metadata_raw) != expected_metadata_sha256.lower():
        raise ValueError("Metadata checksum mismatch")
    metadata = json.loads(metadata_raw)
    if (metadata.get("schema") != SCHEMA or metadata.get("source_sha256") != ARCHIVE_SHA256
            or set(metadata.get("subsets", {})) != set(COUNTS)):
        raise ValueError("Unexpected model metadata")
    check_runtime()
    if metadata.get("runtime") != runtime():
        raise ValueError("Model runtime mismatch")
    model_raw = (directory / MODEL_NAME).read_bytes()
    if digest(model_raw) != metadata.get("model_sha256"):
        raise ValueError("Model checksum mismatch")
    # Deserialize the exact verified bytes, never reopen the original path.
    bundle = joblib.load(io.BytesIO(model_raw))
    if not isinstance(bundle, dict) or set(bundle) != set(COUNTS):
        raise ValueError("Unexpected model subsets")
    for name, entry in bundle.items():
        if set(entry) != {"centers", "lengths", "delta", "estimators"}:
            raise ValueError("Unexpected model fields")
        centers, lengths, delta = entry["centers"], entry["lengths"], entry["delta"]
        if (centers.shape != (43, 21) or np.isinf(centers).any()
                or not np.isfinite(centers).any()
                or lengths.ndim != 1 or lengths.dtype.kind not in "iu"
                or not len(lengths) or (lengths <= 0).any()
                or not np.isfinite(delta) or delta < 0
                or metadata["subsets"][name] != dict(fit_count=len(lengths), delta=delta)):
            raise ValueError("Invalid model preprocessing or calibration")
        models = entry["estimators"]
        if len(models) != 3:
            raise ValueError("Unexpected estimator count")
        for model, loss, q in zip(models, ("absolute_error", "quantile", "quantile"),
                                  (None, .1, .9)):
            if (type(model) is not HistGradientBoostingRegressor or model.loss != loss
                    or model.quantile != q):
                raise ValueError("Unexpected estimator")
            check_is_fitted(model)
            if model.n_features_in_ != 43:
                raise ValueError("Unexpected estimator feature count")
    return bundle


def predict_rows(entry, subset, engines):
    if not engines or any(e.subset != subset or e.unit != i
                          for i, e in enumerate(engines, 1)):
        raise ValueError("Invalid engine sequence")
    for engine in engines:
        readings = np.asarray(engine.readings, dtype=float)
        if (readings.ndim != 2 or readings.shape[1] != 24 or not len(readings)
                or not np.isfinite(readings).all()):
            raise ValueError("Invalid endpoint readings")
    ages = np.array([len(e.readings) for e in engines])
    lengths = entry["lengths"]
    ref = np.array([baseline(lengths, age) for age in ages])
    usable = ages >= 20
    values = ref[:, [1, 0, 2, 0, 2]].copy()
    if usable.any():
        centers = Centers(subset, entry["centers"])
        x = features(centers, [(e, len(e.readings)) for e in engines if len(e.readings) >= 20])
        with threadpool_limits(limits=1):
            point, low, high = predict_estimators(entry["estimators"], x)
        delta = entry["delta"]
        values[usable] = np.c_[point, low, high, np.maximum(low - delta, 0), high + delta]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    return [[subset, i + 1, int(age), int(age < 20), int(age >= lengths.max()),
             *ref[i].tolist(), *values[i].tolist()] for i, age in enumerate(ages)]


def prediction_response(row):
    data = dict(zip(HEADER, row))
    return dict(data, point_outside_interval=not data["wide_low"] <= data["model"] <= data["wide_high"],
                model_status="baseline_short_history" if data["short"] else
                "extrapolation" if data["unsupported"] else "development_model",
                use="simulation research only")


def verify_endpoints(bundle, archive_path):
    raw = Path(archive_path).read_bytes()
    if digest(raw) != ARCHIVE_SHA256:
        raise ValueError("Archive checksum mismatch")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    with ZipFile(io.BytesIO(raw)) as archive:
        for subset, count in COUNTS.items():
            with archive.open(f"test_{subset}.txt") as source:
                engines = parse_training(source, subset)
            if len(engines) != count:
                raise ValueError("Unexpected endpoint count")
            writer.writerows(predict_rows(bundle[subset], subset, engines))
    actual = digest(buffer.getvalue().encode())
    if actual != PREDICTIONS:
        raise ValueError(f"Saved-model prediction checksum mismatch: {actual}")
    return actual


def verification_receipt(directory, metadata_pin, prediction_sha):
    """Describe the completed local verification, including the verifier source."""
    if prediction_sha != PREDICTIONS:
        raise ValueError("Unexpected prediction checksum")
    metadata_raw = (Path(directory) / METADATA_NAME).read_bytes()
    if digest(metadata_raw) != metadata_pin.lower():
        raise ValueError("Metadata checksum mismatch")
    metadata = json.loads(metadata_raw)
    if digest((Path(directory) / MODEL_NAME).read_bytes()) != metadata["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    root = Path(__file__).resolve().parent
    return dict(schema="nasa-verification-v1", metadata_sha256=metadata_pin.lower(),
                model_sha256=metadata["model_sha256"], source_sha256=ARCHIVE_SHA256,
                prediction_sha256=prediction_sha, endpoints=sum(COUNTS.values()),
                runtime=metadata["runtime"], labels_read=False, refit=False,
                verifier_source={name: digest((root / name).read_bytes()) for name in
                    ("nasa_model.py", "nasa_cmapss.py", "nasa_features.py", "nasa_benchmark.py")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("archive", type=Path)
    train.add_argument("directory", type=Path)
    verify = commands.add_parser("verify")
    verify.add_argument("directory", type=Path)
    verify.add_argument("archive", type=Path)
    verify.add_argument("--metadata-sha256", required=True)
    verify.add_argument("--receipt", type=Path)
    infer = commands.add_parser("infer")
    infer.add_argument("directory", type=Path)
    infer.add_argument("subset", choices=COUNTS)
    infer.add_argument("history", type=Path)
    infer.add_argument("--metadata-sha256", required=True)
    args = parser.parse_args()
    if args.command == "train":
        print("Metadata SHA256", train_bundle(args.archive, args.directory))
        print("NASA_MODEL_SAVED")
    else:
        bundle = load_bundle(args.directory, args.metadata_sha256)
        if args.command == "verify":
            prediction_sha = verify_endpoints(bundle, args.archive)
            print("Prediction SHA256", prediction_sha)
            if args.receipt is not None:
                record = verification_receipt(args.directory, args.metadata_sha256, prediction_sha)
                with args.receipt.open("x", encoding="utf-8") as output:
                    json.dump(record, output, sort_keys=True, indent=2, allow_nan=False)
                print("Verification receipt saved", args.receipt)
            print("NASA_SAVED_MODEL_PASS | 707 endpoints | no refit or labels")
        else:
            with args.history.open("rb") as source:
                engines = parse_training(source, args.subset)
            rows = predict_rows(bundle[args.subset], args.subset, engines)
            print(json.dumps([prediction_response(row) for row in rows], indent=2, allow_nan=False))
