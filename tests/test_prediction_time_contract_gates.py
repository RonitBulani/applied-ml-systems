"""Guardrails against known post-event features and immature training labels.

These tests verify code contracts only; historical source-value provenance is
not provable from a retrospective export.
"""
import unittest
from datetime import datetime, timedelta

from train_nyc311_baseline import FEATURES as NYC_FEATURES
from build_nyc311_training import FEATURES as NYC_OUTPUT
from collect_nyc311 import FIELDS as NYC_COLLECTION_FIELDS
from evaluate_olist_windows import FEATURES as OLIST_FEATURES, fold_indices
from compare_olist_promise_features import VARIANTS, PROMISE_INDEX


class PredictionTimeContractTests(unittest.TestCase):
    def test_nyc_predictors_exclude_known_outcomes_and_identifiers(self):
        prohibited = {"closed_date", "status", "unique_key", "agency", "created_date", "over_72h"}
        self.assertTrue(set(NYC_FEATURES).isdisjoint(prohibited))
        self.assertTrue(set(NYC_FEATURES).issubset(set(NYC_OUTPUT)))
        self.assertIn("status", NYC_COLLECTION_FIELDS)
        self.assertIn("closed_date", NYC_COLLECTION_FIELDS)
        self.assertIn("over_72h", NYC_OUTPUT)
        self.assertEqual(tuple(NYC_FEATURES),
                         ("complaint_type", "borough", "channel", "hour", "weekday", "month"))

    def test_olist_baseline_features_exclude_outcomes(self):
        prohibited = {
            "order_status", "order_delivered_customer_date",
            "order_approved_at", "order_delivered_carrier_date",
            "order_estimated_delivery_date", "review_score",
        }
        self.assertTrue(set(OLIST_FEATURES).isdisjoint(prohibited))
        self.assertEqual(OLIST_FEATURES,
                         ("customer_state", "purchase_month", "purchase_weekday", "purchase_hour"))
        self.assertEqual(VARIANTS["purchase_time_plus_promise_provisional"],
                         (PROMISE_INDEX,))

    def test_olist_training_must_precede_gap_and_be_mature_by_fold_start(self):
        start = datetime(2018, 3, 1)
        cases = [
            (start - timedelta(days=46), start - timedelta(days=1), (), 0),
            (start - timedelta(days=46), start, (), 1),  # delivery at cutoff excluded
            (start - timedelta(days=44), start - timedelta(days=1), (), 0),
            (start, start + timedelta(days=10), (), 1),
        ]
        train, validation = fold_indices(cases, "2018-03", gap_days=45)
        self.assertEqual(train, [0])
        self.assertEqual(validation, [3])


if __name__ == "__main__":
    unittest.main()
