import unittest
from datetime import datetime, timedelta

import numpy as np

from evaluate_olist_temporal_calibration import (
    calibrate_sigmoid, previous_month, temporal_indices,
)


class OlistTemporalCalibrationTests(unittest.TestCase):
    def test_previous_month_rolls_over_year(self):
        self.assertEqual(previous_month("2018-01"), "2017-12")
        self.assertEqual(previous_month("2018-03"), "2018-02")

    def test_no_label_future_leakage(self):
        cal_start = datetime(2018, 2, 1)
        valid_start = datetime(2018, 3, 1)
        cases = [
            (datetime(2017, 11, 1), datetime(2018, 1, 10), (), 0),
            (datetime(2017, 11, 15), datetime(2018, 2, 2), (), 1),
            (datetime(2018, 2, 5), datetime(2018, 2, 25), (), 1),
            (datetime(2018, 2, 6), datetime(2018, 3, 2), (), 0),
            (datetime(2018, 3, 3), datetime(2018, 3, 10), (), 1),
        ]
        result = temporal_indices(cases, "2018-03")
        self.assertEqual(result["base_train"], [0])
        self.assertEqual(result["calibration"], [2])
        self.assertEqual(result["validation"], [4])
        self.assertEqual(result["calibration_label_cutoff_exclusive"], valid_start.isoformat())

    def test_reject_non_development_month(self):
        with self.assertRaises(ValueError):
            temporal_indices([], "2018-08")

    def test_sigmoid_returns_valid_probabilities(self):
        cal_pred = np.linspace(0.01, 0.5, 200)
        cal_y = np.array([int(i % 4 == 0) for i in range(200)])
        valid_pred = np.array([0.02, 0.15, 0.3])
        results = calibrate_sigmoid(cal_pred, cal_y, valid_pred)
        self.assertEqual(len(results), len(valid_pred))
        self.assertTrue(np.isfinite(results).all())
        self.assertTrue(np.all((results >= 0) & (results <= 1)))

    def test_calibration_requires_both_classes(self):
        with self.assertRaises(ValueError):
            calibrate_sigmoid([0.1] * 120, [0] * 120, [0.2])


if __name__ == "__main__":
    unittest.main()
