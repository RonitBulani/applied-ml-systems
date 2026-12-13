"""Monitoring decision: matching provenance, explicit triggers and no auto-retraining."""
import unittest
from copy import deepcopy

from decide_nyc311_model_action import decide


def reports():
    fingerprint = "sha-test"
    seasonal = {
        "status": "NYC311_2025_SEASONAL_RELIABILITY_DIAGNOSTIC",
        "test_2026_scored": False, "csv_sha256": fingerprint,
        "train_year": 2024, "validation_year": 2025,
        "model": "request_time_features",
        "by_season": {"2025-03": {"n": 60000}, "2025-09": {"n": 65000}},
        "september_minus_march": {"average_precision": -0.002, "brier": .0004},
    }
    conditional = {
        "status": "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC",
        "test_2026_scored": False, "csv_sha256": fingerprint,
        "train_year": 2024, "validation_year": 2025,
        "model": "request_time_features",
    }
    robustness = {
        "status": "NYC311_CONDITIONAL_CALIBRATION_ROBUSTNESS",
        "test_2026_scored": False, "source_csv_sha256": fingerprint,
        "validation_year": 2025,
        "high_risk_subgroups": {
            "Elevator": {
                "2025-03": {
                    "eligible": True, "high_risk_n": 450,
                    "predicted_above_observed_upper_95_pp": 27.0,
                },
                "2025-09": {
                    "eligible": True, "high_risk_n": 375,
                    "predicted_above_observed_upper_95_pp": 41.0,
                },
            },
        },
    }
    return seasonal, conditional, robustness


class MonitoringTests(unittest.TestCase):
    def test_detects_subgroup_issue_but_refuses_retraining(self):
        result = decide(*reports())
        self.assertEqual(result["decision"], "INVESTIGATE")
        self.assertFalse(result["automatic_retraining_authorised"])
        self.assertFalse(result["deployment_or_promotion_authorised"])
        self.assertEqual(len(result["triggers"]), 2)
        self.assertEqual({t["category"] for t in result["triggers"]}, {"Elevator"})

    def test_without_material_triggers_returns_monitor(self):
        inputs = list(reports())
        inputs[2]["high_risk_subgroups"] = {}
        result = decide(*inputs)
        self.assertEqual(result["decision"], "MONITOR_WITH_LIMITATIONS")
        self.assertEqual(result["triggers"], [])
        self.assertFalse(result["automatic_retraining_authorised"])

    def test_refuses_mismatched_dataset_or_test_use(self):
        inputs = list(reports())
        inputs[1]["csv_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "same dataset"):
            decide(*inputs)
        inputs = list(reports())
        inputs[2]["test_2026_scored"] = True
        with self.assertRaisesRegex(ValueError, "test-contaminated"):
            decide(*inputs)

    def test_large_ranking_drop_is_investigation_not_retraining(self):
        inputs = list(reports())
        inputs[2]["high_risk_subgroups"] = {}
        inputs[0]["september_minus_march"]["average_precision"] = -.08
        result = decide(*inputs)
        self.assertEqual(result["triggers"][0]["code"], "AP_DECLINE")
        self.assertFalse(result["automatic_retraining_authorised"])


if __name__ == "__main__":
    unittest.main()
