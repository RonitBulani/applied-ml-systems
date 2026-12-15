"""Small binary classifier training and probability checks.

The calling study defines the estimator, preprocessing, split and thresholds.
"""

import numpy as np


def _matrix(values):
    array = np.asarray(values)
    if array.ndim != 2 or not array.shape[0] or not array.shape[1]:
        raise ValueError("Expected a nonempty two-dimensional feature matrix")
    return array


def _classes(estimator):
    if not np.array_equal(getattr(estimator, "classes_", None), [0, 1]):
        raise ValueError("Expected ordered binary classes [0, 1]")


def fit_binary(estimator, x, y):
    """Fit a caller-supplied classifier with both binary training labels."""
    x, y = _matrix(x), np.asarray(y)
    if (y.shape != (len(x),) or y.dtype.kind not in "biuf"
            or not np.array_equal(np.unique(y), [0, 1])):
        raise ValueError("Expected aligned binary training labels with both classes")
    estimator.fit(x, y)
    _classes(estimator)
    return estimator


def positive_probabilities(estimator, x, *, feature_count):
    """Check the probability contract without changing or rounding the scores."""
    x = _matrix(x)
    if x.shape[1] != feature_count:
        raise ValueError("Unexpected prediction feature count")
    _classes(estimator)
    probability = np.asarray(estimator.predict_proba(x))
    if (probability.shape != (len(x), 2) or probability.dtype.kind not in "iuf"
            or not np.isfinite(probability).all()
            or ((probability < 0) | (probability > 1)).any()
            or not np.allclose(probability.sum(axis=1), 1., rtol=0, atol=1e-8)):
        raise ValueError("Invalid binary probability output")
    return probability[:, 1]


def fit_predict_binary(estimator, train_x, train_y, valid_x):
    """Validate feature dimensions before fitting and return positive-class scores."""
    train_x, valid_x = _matrix(train_x), _matrix(valid_x)
    if train_x.shape[1] != valid_x.shape[1]:
        raise ValueError("Training and prediction feature counts differ")
    model = fit_binary(estimator, train_x, train_y)
    return positive_probabilities(model, valid_x, feature_count=train_x.shape[1])
