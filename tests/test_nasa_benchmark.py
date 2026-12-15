import unittest
from unittest.mock import Mock

import numpy as np

from nasa_benchmark import baseline, intervals, point_metrics, score, widening


class BenchmarkTests(unittest.TestCase):
    def test_survivors_only(self):
        np.testing.assert_allclose(baseline(np.array([10, 20, 30]), 10), [11, 15, 19])

    def test_unsupported_age(self):
        np.testing.assert_array_equal(baseline(np.array([10, 20]), 20), np.zeros(3))

    def test_equal_engine_weights(self):
        ids = np.array([1] * 9 + [2])
        y = np.array([1] * 9 + [8])
        self.assertEqual(widening(ids, y, np.zeros(10), np.ones(10)), 7)

    def test_no_shrinking(self):
        self.assertEqual(widening(np.array([1]), np.array([5]), np.array([1]), np.array([8])), 0)

    def test_strict_threshold_and_double_weight(self):
        result = point_metrics(np.array([-4., 20., 21.]))
        self.assertEqual(result["over20"], 1 / 3)
        self.assertEqual(result["double"], 86 / 3)

    def test_interval_boundaries(self):
        rows = {name + suffix: np.full(4, value) for name in ("base", "raw", "wide")
                for suffix, value in (("_low", 1), ("_high", 3))}
        result = intervals(rows, np.array([0, 1, 3, 4]))["wide"]
        self.assertEqual(result["coverage"], .5)
        self.assertEqual(result["score"], 7)
        rows["wide_low"][0] = 4
        with self.assertRaises(ValueError):
            intervals(rows, np.arange(4))

    def test_changed_predictions_block_answer_access(self):
        archive = Mock()
        with self.assertRaisesRegex(ValueError, "Prediction checksum"):
            score(b"changed", archive)
        archive.open.assert_not_called()
