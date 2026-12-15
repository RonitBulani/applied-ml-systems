import unittest
from unittest.mock import Mock, patch

import numpy as np

from nasa_benchmark import baseline, check_runtime, fit_predict, predict, widening
from nasa_cmapss import Engine
from nasa_features import Centers, features, fit_centers


def engine(unit=1, length=21, setting=0, sensor=1.0):
    return Engine("FD001", unit, ((setting, 0., 0.) + (sensor,) * 21,) * length)


class RobustnessTests(unittest.TestCase):
    def test_malformed_engine_window(self):
        for row in [(0.,) * 23, (0.,) * 25, (0., float("nan")) + (0.,) * 22]:
            malformed = Engine("FD001", 1, (row,) * 20)
            with self.subTest(width=len(row)), self.assertRaises(ValueError):
                fit_centers([malformed])

    def test_invalid_unused_operating_setting(self):
        centers = fit_centers([engine()])
        row = (0., float("inf"), 0.) + (0.,) * 21
        with self.assertRaises(ValueError):
            features(centers, [(Engine("FD001", 1, (row,) * 20), 20)])

    def test_overflow_in_center(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite preprocessing center"):
            fit_centers([engine(sensor=1e308)])

    def test_overflow_in_adjustment(self):
        values = np.full((43, 21), -1e308)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            features(Centers("FD001", values), [(engine(sensor=1e308), 20)])

    def test_center_shape(self):
        with self.assertRaisesRegex(ValueError, "center shape"):
            features(Centers("FD001", np.zeros((43, 20))), [(engine(), 20)])

    def test_baseline_invalid_age_or_lifetimes(self):
        for lengths, age in [([], 1), ([0, 10], 1), ([float("inf")], 1),
                             ([10], 0), ([10], True), ([10], 1.5)]:
            with self.subTest(lengths=lengths, age=age), self.assertRaises(ValueError):
                baseline(np.array(lengths), age)

    def test_calibration_invalid_ids(self):
        for ids in [[], [0], [-1], [1.5], [True], [[1]]]:
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "engine IDs"):
                widening(ids, [1], [0], [2])

    def test_calibration_invalid_values(self):
        for y, low, high in [([1, 2], [0], [2]), ([np.nan], [0], [2]),
                             ([-1], [0], [2]), ([1], [2], [1]),
                             ([1], [-1], [2]), ([1], [0], [float("inf")])]:
            with self.subTest(y=y, low=low, high=high), self.assertRaises(ValueError):
                widening([1], y, low, high)

    def test_sparse_ids_and_unsigned_values(self):
        self.assertEqual(widening([2, 10**12], [4, 5], [0, 0], [1, 1]), 4)
        self.assertEqual(widening([1], np.array([5], dtype=np.uint64),
                                  np.array([1], dtype=np.uint64),
                                  np.array([8], dtype=np.uint64)), 0)

    @patch("nasa_benchmark.HistGradientBoostingRegressor")
    def test_invalid_arrays_before_training(self, estimator):
        x = np.zeros((2, 43))
        for fit, y, inputs in [(x[:, :-1], [1, 2], x), (x, [-1, 2], x),
                               (x, [1], x), (x, [1, 2], x[:0]),
                               (x, [1, 2], np.full((2, 43), np.nan))]:
            with self.assertRaises(ValueError):
                fit_predict(fit, y, inputs)
        estimator.assert_not_called()

    @patch("nasa_benchmark.HistGradientBoostingRegressor")
    def test_estimator_nonfinite_before_clipping(self, estimator):
        estimator.return_value.predict.return_value = np.array([-np.inf])
        with self.assertRaisesRegex(ValueError, "Invalid estimator output"):
            fit_predict(np.zeros((2, 43)), np.array([1, 2]), np.zeros((1, 43)))

    @patch("nasa_benchmark.fit_predict")
    @patch("nasa_benchmark.prepare")
    def test_short_history_and_unsupported_age(self, prepare, fit):
        training = (engine(length=30), engine(2, length=40))
        centers = fit_centers(training)
        prepare.return_value = (centers, np.array([1, 2]), np.zeros((2, 43)),
                                np.array([10, 8]), np.array([True, False]))
        fit.return_value = (np.array([8., 7.]), np.array([7., 4.]), np.array([9., 10.]))
        short, old = predict(training, (engine(length=19), engine(2, length=31)))
        self.assertEqual(short[2:5], [19, 1, 0])
        self.assertEqual(short[5:], [11.] * 8)
        self.assertEqual(old[2:5], [31, 0, 1])
        self.assertEqual(old[5:8], [0., 0., 0.])
        self.assertEqual(old[8:], [7., 4., 10., 4., 10.])

    @patch("nasa_benchmark.fit_predict")
    @patch("nasa_benchmark.prepare")
    def test_bad_endpoint_before_training(self, prepare, fit):
        training = (engine(),)
        prepare.return_value = (fit_centers(training), np.array([1]), np.zeros((1, 43)),
                                np.array([1]), np.array([True]))
        for group in [(), (engine(unit=2),), (engine(length=0),),
                      (engine(length=1, sensor=float("nan")),)]:
            with self.assertRaises(ValueError):
                predict(training, group)
        fit.assert_not_called()

    @patch("nasa_benchmark.version", return_value="wrong")
    def test_runtime_mismatch(self, version):
        with self.assertRaisesRegex(ValueError, "Expected numpy"):
            check_runtime()
