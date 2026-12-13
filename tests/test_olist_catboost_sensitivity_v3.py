"""Tests of the fixed experiment contract; repository model tests cover data joins."""
import json
import tempfile
import unittest
from pathlib import Path

from compare_olist_catboost_geo_v3 import CATBOOST_PARAMETERS
from evaluate_olist_rolling_origin_v3 import MONTHS
from evaluate_olist_catboost_sensitivity_v3 import (
    CONFIGS, METRICS, VARIANT, mean_metrics, parameters, reference_from_report,
)


class CatBoostSensitivityTests(unittest.TestCase):
    def test_three_unique_configs(self):
        self.assertEqual(len(CONFIGS), 3)
        self.assertEqual(len({tuple(sorted(v.items())) for v in CONFIGS.values()}), 3)

    def test_original_params_unchanged(self):
        original = dict(CATBOOST_PARAMETERS)
        for key in CONFIGS:
            p = parameters(key)
            self.assertEqual(p["random_seed"], 42)
            self.assertFalse(p["allow_writing_files"])
            self.assertEqual(p["loss_function"], "Logloss")
            self.assertLessEqual(p["depth"], 4)
        self.assertEqual(CATBOOST_PARAMETERS, original)

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            parameters("depth5_350")

    def test_mean_metrics(self):
        record = {"metrics": {"roc_auc": 0.7, "average_precision": 0.2, "brier_score": 0.1},
                  "ece_10_bins": 0.04, "top10_recall": 0.25, "log_loss": 0.3}
        result = mean_metrics([record, record])
        self.assertEqual(result["roc_auc"], 0.7)
        self.assertEqual(set(result), set(METRICS))

    def test_empty_records_rejected(self):
        with self.assertRaises(ValueError):
            mean_metrics([])

    def test_reference_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps({"status": "wrong"}))
            with self.assertRaises(ValueError):
                reference_from_report(path)

    def test_reference_reuses_existing_scores(self):
        metric = {"metrics": {"roc_auc": 0.7, "average_precision": 0.2, "brier_score": 0.1},
                  "ece_10_bins": 0.04, "top10_recall": 0.25, "log_loss": 0.3}
        report = {"status": "OLIST_V3_GEO_CATBOOST_DEVELOPMENT_COMPARISON",
                  "months": list(MONTHS), "history": "expanding", "gap_days": 45,
                  "native_catboost_parameters": CATBOOST_PARAMETERS,
                  "folds": [{"month": month, "models": {VARIANT: {"logistic": metric, "catboost": metric}}}
                            for month in MONTHS]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.json"
            path.write_text(json.dumps(report))
            reference = reference_from_report(path)
            self.assertEqual(reference["logistic"]["roc_auc"], 0.7)
            self.assertEqual(reference["catboost_depth5_350"]["top10_recall"], 0.25)


if __name__ == "__main__":
    unittest.main()
