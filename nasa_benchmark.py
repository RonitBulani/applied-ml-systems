"""Replay the fixed NASA endpoint benchmark without modifying the original study."""

import argparse
import csv
import hashlib
import io
import json
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from nasa_cmapss import ARCHIVE_SHA256, load_training, parse_training
from nasa_features import features, prepare

COUNTS = {"FD001": 100, "FD002": 259, "FD003": 100, "FD004": 248}
PREDICTIONS = "634516799535acd487250c32d629f27d7e95a4a794a39fc9c27a35b74fa8243f"
SCORES = "680973a8fb8b9c1757b1ace210160ac7699eda39954a3e8b240b9dddc726e7f1"
HEADER = ("subset unit age short unsupported base_low baseline base_high "
          "model raw_low raw_high wide_low wide_high").split()


def baseline(lengths, age):
    lengths = np.asarray(lengths)
    if (lengths.ndim != 1 or not len(lengths) or lengths.dtype.kind not in "iu"
            or (lengths <= 0).any()):
        raise ValueError("Invalid fitting lifetimes")
    if (isinstance(age, (bool, np.bool_)) or not isinstance(age, (int, np.integer))
            or age <= 0):
        raise ValueError("Invalid prediction age")
    remaining = lengths[lengths > age] - age
    return np.quantile(remaining, [.1, .5, .9]) if len(remaining) else np.zeros(3)


def widening(ids, actual, low, high):
    """Weight each calibration engine equally across its windows."""
    ids = np.asarray(ids)
    actual, low, high = (np.asarray(a, dtype=float) for a in (actual, low, high))
    if (ids.ndim != 1 or not len(ids) or ids.dtype.kind not in "iu"
            or (ids <= 0).any()):
        raise ValueError("Invalid calibration engine IDs")
    if any(a.shape != ids.shape or not np.isfinite(a).all() or (a < 0).any()
           for a in (actual, low, high)) or (low > high).any():
        raise ValueError("Invalid calibration values")
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1 / counts[inverse]
    errors = np.maximum(low - actual, actual - high)
    order = np.argsort(errors)
    index = np.searchsorted(np.cumsum(weights[order]), .8 * weights.sum())
    return max(0., float(errors[order[index]]))


def _checked_arrays(x, y, inputs):
    x, y, inputs = map(np.asarray, (x, y, inputs))
    if (x.ndim != 2 or x.shape[1] != 43 or not len(x)
            or inputs.ndim != 2 or inputs.shape[1] != 43 or not len(inputs)
            or y.shape != (len(x),)
            or not all(np.isfinite(a).all() for a in (x, y, inputs))
            or (y < 0).any()):
        raise ValueError("Invalid fitting or prediction arrays")

    return x, y, inputs


def fit_estimators(x, y):
    """Fit the three frozen estimators without reading endpoint observations."""
    x, y, _ = _checked_arrays(x, y, x)
    models = []
    for loss, quantile in (("absolute_error", None), ("quantile", .1), ("quantile", .9)):
        model = HistGradientBoostingRegressor(
            loss=loss, quantile=quantile, max_iter=75, max_leaf_nodes=12,
            min_samples_leaf=15, early_stopping=False, random_state=42,
        )
        model.fit(x, y)
        models.append(model)
    return tuple(models)


def predict_estimators(models, inputs):
    inputs = np.asarray(inputs)
    if (inputs.ndim != 2 or inputs.shape[1] != 43 or not len(inputs)
            or not np.isfinite(inputs).all() or len(models) != 3):
        raise ValueError("Invalid prediction arrays or estimators")
    predictions = []
    for model in models:
        prediction = model.predict(inputs)
        if prediction.shape != (len(inputs),) or not np.isfinite(prediction).all():
            raise ValueError("Invalid estimator output")
        predictions.append(np.maximum(0, prediction))
    point, low, high = predictions
    low, high = np.sort([low, high], axis=0)
    return point, low, high


def fit_predict(x, y, inputs):
    x, y, inputs = _checked_arrays(x, y, inputs)
    return predict_estimators(fit_estimators(x, y), inputs)


def predict(training, endpoints):
    centers, ids, x, y, fit = prepare(training)
    if not endpoints or any(e.subset != centers.subset or e.unit != i
           for i, e in enumerate(endpoints, 1)):
        raise ValueError("Invalid endpoint subset or unit order")
    lengths = np.array([len(training[i - 1].readings) for i in np.unique(ids[fit])])
    for engine in endpoints:
        readings = np.asarray(engine.readings, dtype=float)
        if (readings.ndim != 2 or readings.shape[1] != 24 or not len(readings)
                or not np.isfinite(readings).all()):
            raise ValueError("Invalid endpoint readings")
    ages = np.array([len(e.readings) for e in endpoints])
    ref = np.array([baseline(lengths, age) for age in ages])
    supported = ages >= 20
    inputs = x[~fit]
    n = len(inputs)
    if supported.any():
        requests = [(e, len(e.readings)) for e in endpoints if len(e.readings) >= 20]
        inputs = np.vstack([inputs, features(centers, requests)])

    point, low, high = fit_predict(x[fit], y[fit], inputs)
    delta = widening(ids[~fit], y[~fit], low[:n], high[:n])
    values = ref[:, [1, 0, 2, 0, 2]].copy()
    values[supported] = np.c_[point[n:], low[n:], high[n:],
                              np.maximum(low[n:] - delta, 0), high[n:] + delta]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite prediction")
    return [[centers.subset, i + 1, int(age), int(age < 20), int(age >= lengths.max()),
             *ref[i].tolist(), *values[i].tolist()] for i, age in enumerate(ages)]


def point_metrics(error):
    return dict(mae=np.mean(abs(error)), rmse=np.sqrt(np.mean(error ** 2)),
                over20=float(np.mean(error > 20)),
                double=np.mean(abs(error) + np.maximum(error, 0)))


def intervals(rows, y):
    result = {"n": len(rows)}
    if len(rows):
        for name in ("base", "raw", "wide"):
            low, high = rows[name + "_low"], rows[name + "_high"]
            if not (high >= low).all():
                raise ValueError("Inverted interval")
            miss = np.maximum(low - y, 0) + np.maximum(y - high, 0)
            result[name] = dict(coverage=float(np.mean((low <= y) & (y <= high))),
                                below=float(np.mean(y < low)), above=float(np.mean(y > high)),
                                width=np.mean(high - low), score=np.mean(high - low + 10 * miss))
    return result


def by_age(rows, y):
    age = rows["age"]
    masks = {"under20": age < 20, "20-100": (age >= 20) & (age <= 100),
             "101-200": (age > 100) & (age <= 200), "over200": age > 200}
    return {key: intervals(rows[m], y[m]) for key, m in masks.items()}


def score(raw, archive):
    # Reject any change to the original predictions before opening answer files.
    if hashlib.sha256(raw).hexdigest() != PREDICTIONS:
        raise ValueError("Prediction checksum mismatch")
    rows = np.genfromtxt(io.BytesIO(raw), names=True, delimiter=",", dtype=None, encoding="utf8")
    rng = np.random.default_rng(42)
    groups, draws, labels = {}, [], []
    for key, count in COUNTS.items():
        x = rows[rows["subset"] == key]
        if not np.array_equal(x["unit"], np.arange(1, count + 1)):
            raise ValueError("Unexpected endpoint IDs")
        with archive.open(f"RUL_{key}.txt") as source:
            answers = np.loadtxt(source, ndmin=2)
        if answers.shape != (count, 1) or not np.isfinite(answers).all() or (answers < 0).any():
            raise ValueError("Invalid remaining lives")
        y = answers[:, 0]
        labels.append(y)
        b, p = x["baseline"] - y, x["model"] - y
        diff = abs(p) - abs(b)
        samples = rng.choice(diff, size=(10000, count), replace=True).mean(axis=1)
        draws.append(samples)
        groups[key] = dict(baseline=point_metrics(b), model=point_metrics(p), diff=diff.mean(),
                           ci=np.percentile(samples, [2.5, 97.5]).tolist(),
                           supported_diff=diff[x["unsupported"] == 0].mean(),
                           intervals=intervals(x, y), age=by_age(x, y))
    ci = np.percentile(np.mean(draws, axis=0), [2.5, 97.5]).tolist()
    headline = {}
    for name in ("baseline", "model"):
        headline[name] = {m: np.mean([g[name][m] for g in groups.values()])
                          for m in groups["FD001"][name]}
    headline.update(diff=np.mean([g["diff"] for g in groups.values()]), ci=ci,
                    consistent=bool(all(g["diff"] < 0 for g in groups.values()) and ci[1] < 0))
    actual = np.concatenate(labels)
    return dict(headline=headline, sets=groups, pooled_intervals=intervals(rows, actual),
                pooled_age=by_age(rows, actual))


def check_runtime():
    for package, expected in {"numpy": "2.3.5", "scipy": "1.17.0", "scikit-learn": "1.8.0",
                              "joblib": "1.5.3", "threadpoolctl": "3.6.0"}.items():
        if version(package) != expected:
            raise ValueError(f"Expected {package}=={expected}")


def replay(path):
    check_runtime()
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Archive checksum mismatch")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    with ZipFile(io.BytesIO(data)) as archive, threadpool_limits(limits=1):
        for key, training in load_training(path):
            with archive.open(f"test_{key}.txt") as source:
                endpoints = parse_training(source, key)
            if len(endpoints) != COUNTS[key]:
                raise ValueError("Unexpected endpoint count")
            writer.writerows(predict(training, endpoints))
        raw = buffer.getvalue().encode()
        print("Prediction SHA256", hashlib.sha256(raw).hexdigest())
        report = score(raw, archive)
    encoded = json.dumps(report, sort_keys=True, allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != SCORES:
        raise ValueError("Evaluation checksum mismatch")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    result = replay(args.archive)
    print(json.dumps(result["headline"], indent=2))
    print("NASA_BENCHMARK_PASS | 707 endpoints | predictions and scores matched")
