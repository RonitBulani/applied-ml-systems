from pathlib import Path
import unittest

from verify_olist_evidence import VALIDATION_MONTHS, artifact_path, expected_metrics


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        scores = dict(precision=0.5, recall=0.5, lift_vs_prevalence=1.0)
        budgets = {"top_5_percent": scores, "top_10_percent": scores}
        metrics = dict(average_precision=0.5, roc_auc=0.5, brier_score=0.25)
        folds = [dict(validation_month=month, metrics=metrics.copy(), train_rows=120,
                      validation_rows=100, calibration={"expected_calibration_error_10_bins": 0.1},
                      alert_budgets=budgets) for month in VALIDATION_MONTHS]
        means = dict(metrics, ece_10bins=0.1)
        for label in budgets:
            means.update({label + "_" + k: v for k, v in scores.items()})
        self.evidence = dict(folds=folds, unweighted_fold_mean=means)

    def test_metric_count(self):
        result = expected_metrics(self.evidence)
        self.assertEqual(len(result), 70)
        self.assertEqual(result["fold_2017_09_training_rows"], 120)

    def test_missing_fold(self):
        self.evidence["folds"].pop()
        with self.assertRaisesRegex(ValueError, "fold order"):
            expected_metrics(self.evidence)

    def test_wrong_mean(self):
        self.evidence["unweighted_fold_mean"]["roc_auc"] = 0.1
        with self.assertRaisesRegex(ValueError, "fold means"):
            expected_metrics(self.evidence)

    def test_nonfinite(self):
        self.evidence["folds"][0]["metrics"]["roc_auc"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid metric"):
            expected_metrics(self.evidence)

    def test_invalid_run_directory(self):
        with self.assertRaisesRegex(ValueError, "invalid run ID"):
            artifact_path(Path.cwd(), "../elsewhere")
