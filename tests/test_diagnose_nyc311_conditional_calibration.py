"""Deterministic tests for conditional calibration and mix decomposition."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from diagnose_nyc311_conditional_calibration import (
    decompose, diagnose, evaluate, summarize,
)


class ConditionalCalibrationTests(unittest.TestCase):
    def test_decomposition_is_exact_and_separates_mix_from_within(self):
        # Bias in A=.20 and B=-.10, stable across periods; only shares change.
        march = {"A": (80, 16), "B": (20, -2)}
        september = {"A": (20, 4), "B": (80, -8)}
        report = decompose(march, september)
        self.assertAlmostEqual(report["march_to_september_signed_bias_change"], -0.18)
        self.assertAlmostEqual(report["complaint_mix_component"], -0.18)
        self.assertAlmostEqual(report["within_category_component"], 0.0)
        self.assertAlmostEqual(report["sum_components"], -0.18)

    def test_within_category_change_without_mix_change(self):
        march = {"A": (50, 5), "B": (50, 0)}
        september = {"A": (50, 15), "B": (50, 0)}
        report = decompose(march, september)
        self.assertAlmostEqual(report["complaint_mix_component"], 0.0)
        self.assertAlmostEqual(report["within_category_component"], 0.1)

    def test_conditional_bins_suppress_small_high_risk_groups(self):
        small = summarize([0, 1], [0.95, 0.92])
        self.assertEqual(small["high_risk_n"], 2)
        self.assertIsNone(small["high_risk_observed"])
        self.assertAlmostEqual(small["signed_bias"], 0.435)

    def test_diagnose_groups_sparse_types_and_preserves_2026(self):
        # A is common (both seasons), B only in March, C only September:
        # uncommon/new types aggregate to OTHER before decomposition.
        years = np.array([2025] * 12 + [2026] * 3)
        cats = ["A"] * 4 + ["B"] * 2 + ["A"] * 4 + ["C"] * 2 + ["A"] * 3
        months = [3] * 6 + [9] * 9
        rows = [{"month": str(m), "complaint_type": c}
                for m, c in zip(months, cats)]
        labels = np.array([0, 1] * 6 + [0, 1, 0])
        probabilities = np.array([0.1, 0.9] * 6)
        # Each season needs 100+ validation cases; verify guard first.
        with self.assertRaisesRegex(ValueError, "Insufficient 2025 seasonal"):
            diagnose(rows, labels, years, probabilities, min_group_rows=3)

        # Scale each synthetic case by 20, with 2026 held separately.
        expanded = [r.copy() for r in rows[:12] for _ in range(20)]
        protected = [r.copy() for r in rows[12:]]
        expanded_years = np.array([2025] * len(expanded) + [2026] * 3)
        expanded_labels = np.array([v for v in labels[:12] for _ in range(20)] + [0, 1, 0])
        expanded_probs = np.array([v for v in probabilities for _ in range(20)])
        result = diagnose(expanded + protected, expanded_labels, expanded_years,
                          expanded_probs, min_group_rows=60)
        self.assertIn("A", result["periods"]["2025-03"]["groups"])
        self.assertIn("OTHER", result["periods"]["2025-09"]["groups"])
        self.assertEqual(result["group_count_excluding_other"], 1)
        self.assertFalse(result["test_2026_scored"])
        self.assertAlmostEqual(
            result["signed_bias_decomposition"]["sum_components"],
            result["signed_bias_decomposition"]["march_to_september_signed_bias_change"],
            places=5,
        )


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict_proba(self, values):
        self.calls.append(len(values))
        p = np.where(np.arange(len(values)) % 2, 0.8, 0.2)
        return np.column_stack([1-p, p])


class EvaluationTests(unittest.TestCase):
    def test_fit_only_2024_predict_only_2025(self):
        years = np.array([2024] * 100 + [2025] * 240 + [2026] * 20)
        labels = np.array([0, 1] * 180)
        rows = []
        for i, year in enumerate(years):
            month = 3 if i < 220 else 9
            rows.append({"complaint_type": "Noise", "borough": "Queens",
                         "channel": "Online", "hour": "12", "weekday": "1",
                         "month": str(month)})
        model = FakeModel()
        fit_sizes = []

        def fitted(name, x, y, fields):
            fit_sizes.append((len(x), len(y)))
            return model

        with tempfile.TemporaryDirectory() as temp:
            with patch("diagnose_nyc311_conditional_calibration.read_data",
                       return_value=(rows, labels, years, "fake-checksum")), \
                 patch("diagnose_nyc311_conditional_calibration.check_dates",
                       return_value={}), \
                 patch("diagnose_nyc311_conditional_calibration.fit_model",
                       side_effect=fitted):
                report = evaluate(Path(temp), min_group_rows=10)
        self.assertEqual(fit_sizes, [(100, 100)])
        self.assertEqual(model.calls, [240])
        self.assertFalse(report["test_2026_scored"])
        self.assertFalse(report["model_updated"])
        self.assertFalse(report["classification_threshold_updated"])


if __name__ == "__main__":
    unittest.main()
