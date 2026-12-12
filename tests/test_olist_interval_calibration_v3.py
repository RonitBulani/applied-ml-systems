import unittest
from datetime import datetime
from types import SimpleNamespace

import numpy as np
from evaluate_olist_interval_calibration_v3 import (
    ALPHA, calibrate, conformal_radius, interval_metrics,
    matured_previous_indices, mean_of,
)


class OlistIntervalCalibrationTests(unittest.TestCase):
    def test_alpha(self):
        self.assertEqual(ALPHA, .2)

    def test_conformal_rank(self):
        y = np.array([0., 1., 2., 3., 4., 5., 6., 7., 8., 9.])
        self.assertEqual(conformal_radius(y, np.zeros(10), np.zeros(10)), 8.)

    def test_zero_radius_when_covered(self):
        self.assertEqual(conformal_radius([5., 6., 7., 8., 9.], [0.]*5, [10.]*5), 0.)

    def test_infinite_radius_if_few_cases(self):
        self.assertEqual(conformal_radius([10.], [0.], [1.]), float('inf'))

    def test_invalid_alpha_rejected(self):
        with self.assertRaises(ValueError):
            conformal_radius([1.], [0.], [2.], 0.)

    def test_bad_calibration_shape_rejected(self):
        with self.assertRaises(ValueError):
            conformal_radius([1., 2.], [0.], [2., 3.])

    def test_interval_calibration_clips_lower_at_zero(self):
        lo, hi = calibrate([1., 3.], [5., 7.], 2.)
        np.testing.assert_array_equal(lo, [0., 1.])
        np.testing.assert_array_equal(hi, [7., 9.])

    def test_negative_radius_rejected(self):
        with self.assertRaises(ValueError):
            calibrate([1.], [3.], -1.)

    def test_metrics(self):
        m = interval_metrics([1., 4., 8.], [0., 2., 5.], [3., 6., 7.])
        self.assertEqual(m['coverage'], .666667)
        self.assertEqual(m['above_upper_rate'], .333333)

    def test_maturity_strict_cutoff(self):
        start = datetime(2018, 3, 1)
        cases = [(datetime(2018, 2, 1), datetime(2018, 2, 28), (), 0),
                 (datetime(2018, 2, 1), start, (), 0),
                 (datetime(2018, 2, 1), datetime(2018, 3, 4), (), 0)]
        np.testing.assert_array_equal(matured_previous_indices(cases, [0, 1, 2], start), [0])

    def test_mean(self):
        self.assertEqual(mean_of([{'x': {'a': .2}}, {'x': {'a': .6}}], 'x')['a'], .4)


if __name__ == '__main__':
    unittest.main()
