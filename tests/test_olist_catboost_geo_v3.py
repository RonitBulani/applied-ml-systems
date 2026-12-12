import unittest
import numpy as np
from compare_olist_catboost_geo_v3 import (
    CATBOOST_PARAMETERS, VARIANTS, build_native_frame, score, summarize,
)
from evaluate_olist_geo_ablation_v3 import feature_columns


class CatBoostGeoComparisonTests(unittest.TestCase):
    def sample(self):
        x = np.empty((4, 18), dtype=object)
        x[:] = 1.0
        for i in (0, 1, 2, 3, 9, 10):
            x[:, i] = ["SP", "RJ", "SP", "MG"]
        x[:, 14] = [2.0, float("nan"), 4.0, 5.0]
        x[:, 15] = [0, 1, 0, 0]
        x[:, 16] = [0, 0, 1, 0]
        x[:, 17] = [0.2, float("nan"), 0.4, 0.5]
        return x

    def test_same_columns_as_logistic(self):
        x = self.sample()
        for variant in VARIANTS:
            f, cats = build_native_frame(x, variant)
            c, n = feature_columns(variant)
            self.assertEqual(list(f.columns), [f"categorical_{i}" for i in c] +
                             [f"numeric_{i}" for i in n])
            self.assertEqual(cats, [f"categorical_{i}" for i in c])
            self.assertEqual(len(f), 4)

    def test_missing_numeric_survives_for_catboost(self):
        f, _ = build_native_frame(self.sample(), "plus_distance")
        self.assertTrue(np.isnan(f.loc[1, "numeric_14"]))

    def test_categorical_column_is_string(self):
        f, _ = build_native_frame(self.sample(), "plus_distance")
        self.assertEqual(f.loc[0, "categorical_0"], "SP")

    def test_reject_infinite_values(self):
        x = self.sample()
        x[0, 14] = float("inf")
        with self.assertRaises(ValueError):
            build_native_frame(x, "plus_distance")

    def test_reject_unknown_variant(self):
        with self.assertRaises(ValueError):
            build_native_frame(self.sample(), "nonexistent")

    def test_predictions_scored(self):
        r = score(np.array([0, 1, 0, 1]), np.array([.1, .9, .3, .8]))
        self.assertIn("log_loss", r)
        self.assertEqual(r["metrics"]["orders"], 4)

    def test_reject_invalid_predictions(self):
        for p in ([.1, 1.1], [float("nan"), .3]):
            with self.assertRaises(ValueError):
                score(np.array([0, 1]), p)

    def test_summary_deltas_are_independent(self):
        r = {"metrics": {"roc_auc": .7, "average_precision": .2, "brier_score": .08},
             "ece_10_bins": .05, "top10_recall": .3, "log_loss": .3}
        folds = [{"models": {v: {"logistic": r, "catboost": r} for v in VARIANTS}}]
        result = summarize(folds)
        self.assertEqual(result[VARIANTS[0]]["catboost"]["roc_auc"], .7)

    def test_parameter_settings_avoid_fold_early_stopping(self):
        self.assertFalse(CATBOOST_PARAMETERS["allow_writing_files"])
        self.assertNotIn("early_stopping_rounds", CATBOOST_PARAMETERS)
        self.assertEqual(CATBOOST_PARAMETERS["random_seed"], 42)


if __name__ == "__main__":
    unittest.main()
