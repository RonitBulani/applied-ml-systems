"""Preserve both project report schemas when sharing binary probability metrics."""
import unittest

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from ml_common.metrics import probability_scores
from train_nyc311_baseline import metrics as nyc_metrics
from evaluate_olist_windows import evaluate as olist_evaluate


class SharedProbabilityMetricsTests(unittest.TestCase):
    def test_shared_scores_match_sklearn_reference(self):
        y = np.array([0, 1, 0, 1, 1, 0], dtype=int)
        p = np.array([0.05, 0.7, 0.1, 0.8, 0.4, 0.6], dtype=float)
        actual = probability_scores(y, p)
        expected = {
            "average_precision": round(float(average_precision_score(y, p)), 6),
            "roc_auc": round(float(roc_auc_score(y, p)), 6),
            "brier_score": round(float(brier_score_loss(y, p)), 6),
        }
        self.assertEqual(actual, expected)

    def test_existing_nyc_schema_and_values(self):
        y = np.array([0, 1, 0, 1], dtype=int)
        p = np.array([0.2, 0.8, 0.3, 0.7])
        actual = nyc_metrics(y, p, threshold=0.5)
        self.assertEqual(actual, {
            "n": 4, "positive": 2, "positive_rate": 0.5,
            "average_precision_pr_auc": 1.0, "roc_auc": 1.0,
            "brier_score": 0.065, "threshold": 0.5,
            "precision": 1.0, "recall": 1.0, "f1": 1.0,
            "tp": 2, "fp": 0, "tn": 2, "fn": 0,
        })

    def test_existing_olist_schema_and_values(self):
        y = np.array([0, 1, 0, 1], dtype=int)
        p = np.array([0.2, 0.8, 0.3, 0.7])
        actual = olist_evaluate(y, p)
        self.assertEqual(actual, {
            "orders": 4, "late": 2, "late_rate": 0.5,
            "average_precision": 1.0, "roc_auc": 1.0, "brier_score": 0.065,
        })

    def test_nyc_single_class_roc_auc_remains_none(self):
        y = np.array([0, 0, 0], dtype=int)
        p = np.array([0.1, 0.2, 0.3])
        self.assertIsNone(nyc_metrics(y, p)["roc_auc"])


if __name__ == "__main__":
    unittest.main()
