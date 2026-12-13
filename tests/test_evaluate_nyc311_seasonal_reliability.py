"""Regression tests for NYC 311 fixed-model seasonal reliability analysis."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from evaluate_nyc311_seasonal_reliability import (
    calibration_bins, season_metrics, evaluate,
)


class CalibrationTests(unittest.TestCase):
    def test_equal_width_bins_and_ece(self):
        result = calibration_bins(np.array([0, 1, 0, 1]),
                                  np.array([0.1, 0.9, 0.2, 0.8]), n_bins=2)
        self.assertEqual(result["ece_equal_width"], 0.15)
        self.assertEqual(result["bins"][0]["n"], 2)
        self.assertEqual(result["bins"][1]["n"], 2)
        self.assertEqual(result["bins"][0]["observed_rate"], 0.0)
        self.assertEqual(result["bins"][1]["observed_rate"], 1.0)

    def test_invalid_probabilities_rejected(self):
        for scores in ([0.1, float("nan")], [-0.1, 0.5], [1.1, 0.5]):
            with self.subTest(scores=scores):
                with self.assertRaises(ValueError):
                    calibration_bins([0, 1], scores)
        with self.assertRaises(ValueError):
            calibration_bins([0, 2], [0.1, 0.9])
        with self.assertRaises(ValueError):
            calibration_bins([0], [0.2, 0.3])

    def test_empty_bins_and_probability_one(self):
        result = calibration_bins([0, 1], [0.0, 1.0], n_bins=10)
        self.assertEqual(result["bins"][-1]["n"], 1)
        self.assertIsNone(result["bins"][4]["observed_rate"])

    def test_season_requires_both_labels(self):
        with self.assertRaises(ValueError):
            season_metrics(np.zeros(100, dtype=int), np.full(100, 0.2))


class FakeModel:
    def __init__(self):
        self.counts = []

    def predict_proba(self, values):
        self.counts.append(len(values))
        probability = np.where(np.arange(len(values)) % 2 == 0, 0.15, 0.8)
        return np.column_stack([1 - probability, probability])


class EvaluationTests(unittest.TestCase):
    def test_uses_2024_to_fit_and_only_2025_for_predictions(self):
        # 100 train + 100 cases in each 2025 month + 50 protected 2026
        labels = np.tile([0, 1], 175).astype(int)
        years = np.array([2024] * 100 + [2025] * 200 + [2026] * 50)
        rows = []
        for idx, year in enumerate(years):
            month = 3 if idx < 200 else 9
            if year == 2026:
                month = 9
            rows.append({
                "complaint_type": "Noise", "borough": "Queens",
                "channel": "Online", "hour": "12",
                "weekday": "1", "month": str(month),
            })
        model = FakeModel()
        observed_train_sizes = []

        def fake_fit(kind, x, y, fields):
            observed_train_sizes.append((len(x), len(y), kind))
            return model

        with tempfile.TemporaryDirectory() as directory:
            with patch("evaluate_nyc311_seasonal_reliability.read_data",
                       return_value=(rows, labels, years, "synthetic-sha")), \
                 patch("evaluate_nyc311_seasonal_reliability.check_dates",
                       return_value={"2024-03": 50, "2024-09": 50,
                                     "2025-03": 100, "2025-09": 100, "2026-09": 50}), \
                 patch("evaluate_nyc311_seasonal_reliability.fit_model",
                       side_effect=fake_fit):
                result = evaluate(Path(directory))

        self.assertEqual(observed_train_sizes, [(100, 100, "request_time_features")])
        self.assertEqual(model.counts, [200])
        self.assertFalse(result["test_2026_scored"])
        self.assertEqual(result["by_season"]["2025-03"]["n"], 100)
        self.assertEqual(result["by_season"]["2025-09"]["n"], 100)
        self.assertEqual(result["threshold"], 0.40)
        self.assertEqual(result["csv_sha256"], "synthetic-sha")


if __name__ == "__main__":
    unittest.main()
