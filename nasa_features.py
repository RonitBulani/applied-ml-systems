"""C-MAPSS training features for the frozen endpoint study."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold

from nasa_cmapss import ENGINE_COUNTS, load_training


@dataclass(frozen=True)
class Centers:
    subset: str
    values: np.ndarray


def partition(engines):
    """Recreate the first shuffled fold on ascending engine IDs."""
    if not engines or len(engines) != ENGINE_COUNTS.get(engines[0].subset):
        raise ValueError("Expected a complete training subset")
    if any(e.subset != engines[0].subset or e.unit != i
           for i, e in enumerate(engines, 1)):
        raise ValueError("Mixed subsets or unexpected unit order")
    fit, cal = next(KFold(5, shuffle=True, random_state=42).split(engines))
    return tuple(engines[i] for i in fit), tuple(engines[i] for i in cal)


def _settings(values):
    rounded = np.rint(values)
    if not np.all((rounded >= 0) & (rounded <= 42)):
        raise ValueError("Operating setting outside supported range")
    return rounded.astype(int)


def checked_window(engine, cycle):
    """Validate a 20-cycle window even for an Engine constructed in memory."""
    window = np.asarray(engine.history(cycle), dtype=float)
    if window.shape != (20, 24) or not np.isfinite(window).all():
        raise ValueError("Expected finite 20-cycle window with 24 readings per cycle")
    return window


def fit_centers(fitting):
    """Use only the first 20 observations of each fitting engine."""
    if not fitting or any(e.subset != fitting[0].subset for e in fitting):
        raise ValueError("Expected one nonempty fitting subset")
    if len({e.unit for e in fitting}) != len(fitting):
        raise ValueError("Repeated fitting engine")
    early = np.vstack([checked_window(e, 20) for e in fitting])
    settings = _settings(early[:, 0])
    values = np.full((43, 21), np.nan)
    for setting in np.unique(settings):
        with np.errstate(over="ignore", invalid="ignore"):
            center = early[settings == setting, 3:].mean(axis=0)
        if not np.isfinite(center).all():
            raise ValueError("Nonfinite preprocessing center")
        values[setting] = center
    values.setflags(write=False)
    return Centers(fitting[0].subset, values)


def features(centers, requests):
    """Return age, 21 adjusted means and 21 slopes for (engine, cycle) pairs."""
    requests = tuple(requests)
    if not requests or any(e.subset != centers.subset for e, _ in requests):
        raise ValueError("Expected requests from the fitted subset")
    if centers.values.shape != (43, 21):
        raise ValueError("Unexpected preprocessing center shape")
    windows = np.stack([checked_window(e, t) for e, t in requests])
    settings = _settings(windows[:, :, 0])
    with np.errstate(over="ignore", invalid="ignore"):
        adjusted = windows[:, :, 3:] - centers.values[settings]
    if not np.isfinite(adjusted).all():
        raise ValueError("Unseen operating setting or nonfinite sensor")
    time = np.arange(20) - 9.5
    with np.errstate(over="ignore", invalid="ignore"):
        slopes = np.einsum("i,nij->nj", time, adjusted) / 665.0
        ages = np.array([t for _, t in requests])
        result = np.c_[ages, adjusted.mean(axis=1), slopes]
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite feature")
    return result


def training_grid(engines):
    """Return unit, age and target arrays separately from the feature inputs."""
    rows = [(e.unit, t, len(e.readings) - t)
            for e in engines for t in range(20, len(e.readings), 10)]
    if not rows:
        raise ValueError("No eligible training windows")
    return np.asarray(rows, dtype=int).T


def prepare(engines):
    fitting, calibration = partition(engines)
    centers = fit_centers(fitting)
    units, ages, targets = training_grid(engines)
    fit = np.isin(units, [e.unit for e in fitting])
    if set(units[~fit]) != {e.unit for e in calibration}:
        raise ValueError("Missing calibration windows")
    if set(units[fit]) != {e.unit for e in fitting}:
        raise ValueError("Missing fitting windows")
    x = features(centers, ((engines[u - 1], int(t)) for u, t in zip(units, ages)))
    return centers, units, x, targets, fit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    for name, group in load_training(args.archive):
        _, ids, matrix, y, mask = prepare(group)
        print(name, "fit windows", mask.sum(), "calibration windows", (~mask).sum(),
              "features", matrix.shape[1])
    print("NASA_FEATURE_AUDIT_PASS")
