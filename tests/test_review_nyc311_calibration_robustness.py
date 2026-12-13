"""Regression checks for aggregate NYC 311 calibration robustness."""
import unittest

from review_nyc311_calibration_robustness import wilson, review


def fixture():
    # Two common categories and OTHER in both periods.
    # A changes bias, B stable; totals are intentionally small synthetic cells.
    def group(n, bias, hi_n=0, high_observed=None, predicted=None):
        return {
            "n": n, "signed_bias": bias, "high_risk_n": hi_n,
            "high_risk_observed": high_observed,
            "high_risk_predicted": predicted,
        }
    return {
        "status": "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC",
        "test_2026_scored": False,
        "csv_sha256": "synthetic-fingerprint",
        "minimum_per_season_group_rows": 300,
        "periods": {
            "2025-03": {"groups": {
                "A": group(1100, 0.1, 200, 0.6, 0.95),
                "B": group(600, -0.1),
                "OTHER": group(450, 0.0),
            }},
            "2025-09": {"groups": {
                "A": group(1200, 0.2, 200, 0.5, 0.94),
                "B": group(510, -0.1),
                "OTHER": group(520, 0.0),
            }},
        },
        "signed_bias_decomposition": {
            "march_to_september_signed_bias_change": round(
                (1200*.2 + 510*(-.1)) / 2230 -
                (1100*.1 + 600*(-.1)) / 2150, 6),
        },
    }


class RobustnessTests(unittest.TestCase):
    def test_wilson_interval(self):
        lower, upper = wilson(50, 100)
        self.assertLess(lower, .5)
        self.assertGreater(upper, .5)
        self.assertAlmostEqual(lower, .403832, places=5)
        with self.assertRaises(ValueError):
            wilson(3, 2)

    def test_threshold_sensitivity_preserves_total_change(self):
        result = review(fixture())
        sensitivity = result["minimum_group_sensitivity"]
        self.assertEqual([x["retained_complaint_types"] for x in sensitivity],
                         [2, 2, 1])
        delta = sensitivity[0]["signed_bias_change"]
        for row in sensitivity:
            self.assertAlmostEqual(row["signed_bias_change"], delta, places=5)
            self.assertAlmostEqual(
                row["complaint_mix_component"] + row["within_category_component"],
                row["signed_bias_change"], places=5)
        self.assertFalse(result["test_2026_scored"])

    def test_high_risk_interval_and_overprediction(self):
        result = review(fixture())
        march = result["high_risk_subgroups"].get("Elevator")
        self.assertIsNone(march)
        self.assertEqual(result["source_csv_sha256"], "synthetic-fingerprint")

    def test_reject_wrong_report(self):
        bad = fixture()
        bad["test_2026_scored"] = True
        with self.assertRaises(ValueError):
            review(bad)


if __name__ == "__main__":
    unittest.main()
