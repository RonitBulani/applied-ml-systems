import unittest

import numpy as np

from evaluate_olist_alert_budgets import calibration, top_budget, validate_predictions


class OlistAlertBudgetTests(unittest.TestCase):
    def test_top_budget_uses_ceil_and_captures_positives(self):
        y = [0, 1, 0, 1, 0, 0, 1]
        p = [0.2, 0.9, 0.1, 0.8, 0.4, 0.3, 0.7]
        top = top_budget(y, p, 0.10)
        self.assertEqual(top["selected_rows"], 1)
        self.assertEqual(top["late_in_selected"], 1)
        self.assertEqual(top["precision"], 1)
        self.assertEqual(top["recall"], round(1 / 3, 6))

    def test_stable_tie_is_documented(self):
        y = [0, 1, 1, 0]
        p = [0.7, 0.7, 0.7, 0.1]
        top = top_budget(y, p, 0.25)
        self.assertEqual(top["selected_rows"], 1)
        self.assertEqual(top["late_in_selected"], 0)
        self.assertEqual(top["boundary_tie_count"], 3)

    def test_calibration_includes_unit_probability(self):
        cal = calibration([1, 0, 1, 0], [1.0, 0.0, 0.99, 0.01])
        self.assertEqual(sum(row["orders"] for row in cal["bins"]), 4)
        self.assertEqual(cal["bins"][-1]["orders"], 2)
        self.assertEqual(cal["bins"][0]["orders"], 2)

    def test_invalid_predictions_rejected(self):
        for p in ([0.2, float("nan")], [0.2, 1.2], [0.2]):
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    validate_predictions([0, 1], p)

    def test_budget_requires_valid_fraction(self):
        with self.assertRaises(ValueError):
            top_budget([1, 0], [0.7, 0.2], 0)


if __name__ == "__main__":
    unittest.main()
