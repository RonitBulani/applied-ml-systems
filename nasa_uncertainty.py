"""Descriptive uncertainty checks for the frozen NASA benchmark."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from nasa_benchmark import COUNTS, PREDICTIONS, check_runtime, fit_predict, widening
from nasa_cmapss import ARCHIVE_SHA256, load_training
from nasa_features import prepare

ENDPOINT_SHA256 = "3e9ec233f26561e5936ffda33c49feae5e64109c7c44961eb9f1906bf9f7175c"


def checked_bytes(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return raw


def summarize(y, point, low, high, weights=None):
    """Measure both tails, interval score and point/interval consistency."""
    y, point, low, high = map(np.asarray, (y, point, low, high))
    if y.ndim != 1 or any(a.shape != y.shape for a in (point, low, high)):
        raise ValueError("Expected aligned one-dimensional arrays")
    if not all(np.isfinite(a).all() for a in (y, point, low, high)):
        raise ValueError("Nonfinite values")
    if (low > high).any() or any((a < 0).any() for a in (y, point, low, high)):
        raise ValueError("Invalid remaining life or interval")
    if not len(y):
        return {"n": 0}
    if weights is not None:
        weights = np.asarray(weights)
        if weights.shape != y.shape or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Invalid weights")
    below, above = y < low, y > high

    def mean(value):
        return float(np.average(value, weights=weights))

    return dict(n=len(y), coverage=mean(~(below | above)), below=mean(below),
                above=mean(above), width=mean(high - low),
                score=mean(high - low + 10 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))),
                mae=mean(abs(point - y)), bias=mean(point - y),
                over20=mean(point - y > 20),
                outside=int(((point < low) | (point > high)).sum()))


def endpoint_groups(rows, actual):
    """Retrospective groups. Actual RUL is unavailable at prediction time."""
    groups = {"all": np.ones(len(rows), dtype=bool),
              "RUL 0-30": actual <= 30,
              "RUL 31-100": (actual > 30) & (actual <= 100),
              "RUL >100": actual > 100,
              "age <20": rows["age"] < 20,
              "age 20-100": (rows["age"] >= 20) & (rows["age"] <= 100),
              "age 101-200": (rows["age"] > 100) & (rows["age"] <= 200),
              "age >200": rows["age"] > 200}
    return {name: summarize(actual[m], rows["model"][m], rows["wide_low"][m],
                            rows["wide_high"][m]) for name, m in groups.items()}


def show(name, result):
    if not result["n"]:
        print(name, "N=0")
        return
    print(f"{name:16} {result['n']:4}  {result['coverage']:7.1%} "
          f"{result['below']:7.1%} {result['above']:7.1%} "
          f"{result['width']:7.2f} {result['score']:7.2f} "
          f"{result['bias']:+7.2f} {result['over20']:7.1%} {result['outside']:4}")


def calibration_diagnostics(training):
    _, ids, x, y, fit = prepare(training)
    ids, actual = ids[~fit], y[~fit]
    point, low, high = fit_predict(x[fit], y[fit], x[~fit])
    weights = 1 / np.bincount(ids)[ids]
    delta = widening(ids, actual, low, high)
    raw = summarize(actual, point, low, high, weights)
    wide = summarize(actual, point, np.maximum(low - delta, 0), high + delta, weights)
    # Influence of individual calibration engines, without changing the frozen adjustment.
    omitted = []
    for unit in np.unique(ids):
        mask = ids != unit
        omitted.append(widening(ids[mask], actual[mask], low[mask], high[mask]))
    return delta, raw, wide, min(omitted), max(omitted)


def audit(data_path, endpoint_path):
    check_runtime()
    source = checked_bytes(data_path, ARCHIVE_SHA256)
    original = checked_bytes(endpoint_path, ENDPOINT_SHA256)
    with ZipFile(io.BytesIO(original)) as endpoint:
        raw = endpoint.read("predictions.csv")
        reference = json.loads(endpoint.read("lock.json"))["sets"]
    if hashlib.sha256(raw).hexdigest() != PREDICTIONS:
        raise ValueError("Prediction checksum mismatch")
    rows = np.genfromtxt(io.BytesIO(raw), names=True, delimiter=",", dtype=None, encoding="utf8")
    print("Archived endpoint diagnostics | exploratory only")
    print("Group               N  coverage   below   above   width   score    bias   over20  outside")
    with ZipFile(io.BytesIO(source)) as archive:
        for key, count in COUNTS.items():
            block = rows[rows["subset"] == key]
            if not np.array_equal(block["unit"], np.arange(1, count + 1)):
                raise ValueError("Unexpected endpoint identifiers")
            with archive.open(f"RUL_{key}.txt") as f:
                actual = np.loadtxt(f, ndmin=2)
            if actual.shape != (count, 1):
                raise ValueError("Unexpected answer dimensions")
            y = actual[:, 0]
            print(key)
            show("raw", summarize(y, block["model"], block["raw_low"], block["raw_high"]))
            for name, result in endpoint_groups(block, y).items():
                show(name, result)
    print("Calibration windows | engine-weighted descriptive results")
    with threadpool_limits(limits=1):
        for key, training in load_training(data_path):
            delta, raw, wide, smallest, largest = calibration_diagnostics(training)
            if delta != reference[key]["delta"]:
                raise ValueError(f"{key}: archived calibration adjustment differs")
            print(f"{key} delta {delta:.6f} | leave-one-engine-out range {smallest:.3f} to {largest:.3f}")
            show("raw", raw)
            show("wide", wide)
    print("NASA_UNCERTAINTY_AUDIT_PASS | original predictions unchanged | no retuning")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("endpoint", type=Path)
    args = parser.parse_args()
    audit(args.archive, args.endpoint)
