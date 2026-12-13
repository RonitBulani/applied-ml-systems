"""Read-only portfolio walkthrough receipt validation tests."""
import unittest
from portfolio_evidence_walkthrough import make_receipt


def fixture():
    checksum = "synthetic-sha"
    seasonal = {
        "status": "NYC311_2025_SEASONAL_RELIABILITY_DIAGNOSTIC",
        "test_2026_scored": False, "csv_sha256": checksum,
    }
    conditional = {
        "status": "NYC311_2025_CONDITIONAL_CALIBRATION_DIAGNOSTIC",
        "test_2026_scored": False, "csv_sha256": checksum,
    }
    robustness = {
        "status": "NYC311_CONDITIONAL_CALIBRATION_ROBUSTNESS",
        "test_2026_scored": False, "source_csv_sha256": checksum,
        "high_risk_subgroups": {
            "Elevator": {
                "2025-03": {"high_risk_n": 450, "prediction_above_observed_pp": 31.933},
                "2025-09": {"high_risk_n": 375, "prediction_above_observed_pp": 45.955},
            }
        },
    }
    decision = {
        "status": "NYC311_DEVELOPMENT_MONITORING_DECISION",
        "new_test_evaluation_performed": False, "source_csv_sha256": checksum,
        "decision": "INVESTIGATE",
        "triggers": [{"code": "HIGH_RISK_OVERPREDICTION", "category": "Elevator"}],
        "automatic_retraining_authorised": False,
        "deployment_or_promotion_authorised": False,
    }
    months = ("2017-09", "2017-11", "2018-01", "2018-03", "2018-05")
    names = ("purchase_time_location", "purchase_time_plus_promise_provisional",
             "purchase_time_cart_promise_provisional")
    models = {
        name: {"alert_budgets": {"top_10_percent": {
            "selected_rows": 10, "late_in_selected": 3, "precision": .3, "recall": .3}}}
        for name in names
    }
    olist = {
        "status": "OLIST_DEVELOPMENT_ALERT_BUDGET_AND_CALIBRATION",
        "validation_months": list(months), "purchase_gap_days": 45,
        "predeclared_alert_budgets": [0.05, 0.1],
        "folds": [{"validation_month": month, "validation_rows": 100,
                   "validation_late": 10, "models": models} for month in months],
        "unweighted_fold_mean": {name: {
            "roc_auc": .6, "top_10_percent": {"precision": .3, "recall": .3}}
            for name in names},
    }
    return [seasonal, conditional, robustness, decision, olist]


class PortfolioEvidenceTests(unittest.TestCase):
    def test_valid_aggregate_receipt(self):
        result = make_receipt(*fixture())
        self.assertTrue(result["no_new_model_training_or_test_scoring"])
        self.assertEqual(result["nyc311"]["monitoring_decision"], "INVESTIGATE")
        self.assertEqual(result["nyc311"]["subgroup_alert_count"], 1)
        self.assertEqual(result["olist"]["research_candidate"],
                         "purchase_time_plus_promise_provisional")

    def test_reject_mismatched_fingerprint(self):
        reports = fixture()
        reports[1]["csv_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "fingerprints"):
            make_receipt(*reports)

    def test_reject_retraining_approval(self):
        reports = fixture()
        reports[3]["automatic_retraining_authorised"] = True
        with self.assertRaisesRegex(ValueError, "retraining"):
            make_receipt(*reports)

    def test_reject_final_period_or_changed_budgets(self):
        reports = fixture()
        reports[4]["validation_months"][-1] = "2018-06"
        with self.assertRaisesRegex(ValueError, "fold policy"):
            make_receipt(*reports)
        reports = fixture()
        reports[4]["predeclared_alert_budgets"] = [.20]
        with self.assertRaisesRegex(ValueError, "budgets"):
            make_receipt(*reports)

    def test_reject_invalid_counts(self):
        reports = fixture()
        reports[4]["folds"][0]["models"]["purchase_time_location"]["alert_budgets"]["top_10_percent"]["late_in_selected"] = 11
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            make_receipt(*reports)


if __name__ == "__main__":
    unittest.main()
