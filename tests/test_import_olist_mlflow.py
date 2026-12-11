import unittest

from import_olist_mlflow import validate


def valid_report():
    months = ["2017-09", "2017-11", "2018-01", "2018-03", "2018-05"]
    names = ("constant", "purchase_time_location", "plus_all_cart", "cart_hist_gradient_boosting")
    values = {n: {"average_precision": 0.1, "roc_auc": 0.6, "brier_score": 0.04} for n in names}
    return {
        "status": "OLIST_FIXED_NONLINEAR_DEVELOPMENT_COMPARISON",
        "validation_months": months, "purchase_gap_days": 45,
        "unweighted_fold_mean": values,
        "folds": [{"validation_month": m, "models": values} for m in months],
    }


class OlistMlflowImportTests(unittest.TestCase):
    def test_valid_report(self):
        means, folds = validate(valid_report())
        self.assertEqual(len(means), 4)
        self.assertEqual(len(folds), 5)

    def test_rejects_wrong_status(self):
        report = valid_report()
        report["status"] = "NOT_OLIST"
        with self.assertRaises(ValueError):
            validate(report)

    def test_rejects_missing_fold_metrics(self):
        report = valid_report()
        report["folds"][0]["models"] = {}
        with self.assertRaises(ValueError):
            validate(report)

    def test_rejects_altered_months(self):
        report = valid_report()
        report["validation_months"][-1] = "2018-07"
        with self.assertRaises(ValueError):
            validate(report)


if __name__ == "__main__":
    unittest.main()
