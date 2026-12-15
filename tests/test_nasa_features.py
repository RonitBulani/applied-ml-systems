import unittest

import numpy as np

from nasa_cmapss import Engine
from nasa_features import features, fit_centers, partition, prepare, training_grid


def engine(unit=1, n=21, offset=0, setting=0, subset="FD001"):
    return Engine(subset, unit, tuple((setting, 0, 0) + (offset + i,) * 21
                                      for i in range(n)))


class FeatureTests(unittest.TestCase):
    def test_known_linear_signal(self):
        centers = fit_centers([engine()])
        x = features(centers, [(engine(2, offset=3), 21)])
        self.assertEqual(x.shape, (1, 43))
        np.testing.assert_array_equal(x[0], [21] + [4] * 21 + [1] * 21)

    def test_future_and_target_excluded(self):
        a, b = engine(), engine(n=51)
        ca, cb = fit_centers([a]), fit_centers([b])
        np.testing.assert_array_equal(ca.values, cb.values)
        np.testing.assert_array_equal(features(ca, [(a, 20)]), features(cb, [(b, 20)]))
        np.testing.assert_array_equal(training_grid([b])[2], [31, 21, 11, 1])

    def test_excludes_failure_cycle(self):
        np.testing.assert_array_equal(training_grid([engine(n=40)])[1], [20, 30])
        with self.assertRaises(ValueError):
            training_grid([engine(n=20)])

    def test_setting_specific_means(self):
        c = fit_centers([engine(), engine(2, offset=100, setting=10)])
        x = features(c, [(engine(3, offset=100, setting=9.9), 20)])
        np.testing.assert_array_equal(x[0, 1:22], np.zeros(21))

    def test_bad_requests(self):
        c = fit_centers([engine()])
        for e in [engine(setting=1), engine(setting=-1), engine(setting=43),
                  engine(subset="FD002"), engine(offset=float("inf"))]:
            with self.subTest(unit=e.unit), self.assertRaises(ValueError):
                features(c, [(e, 20)])

    def test_invalid_partitions(self):
        group = [engine(i) for i in range(1, 101)]
        for bad in [group[:-1], group[::-1], group[:-1] + [engine(100, subset="FD002")]]:
            with self.assertRaises(ValueError):
                partition(bad)
        with self.assertRaises(ValueError):
            fit_centers([group[0], group[0]])

    def test_calibration_cannot_change_fit(self):
        group = [engine(i) for i in range(1, 101)]
        c, ids, x, _, fit = prepare(group)
        self.assertEqual(fit.sum(), 80)
        self.assertFalse(set(ids[fit]) & set(ids[~fit]))
        changed = [engine(e.unit, offset=1000) if e.unit in ids[~fit] else e for e in group]
        other, _, z, _, _ = prepare(changed)
        np.testing.assert_array_equal(c.values, other.values)
        np.testing.assert_array_equal(x[fit], z[fit])
        self.assertFalse(np.array_equal(x[~fit], z[~fit]))
