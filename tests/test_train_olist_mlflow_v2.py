import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from compare_olist_promise_features import make_model
from train_olist_mlflow_v2 import (
    MODELS, SOURCE_FILES, configuration_fingerprint, prepare_folds,
    selected_columns, sha256_file, source_manifest,
)


class OlistMlflowV2Tests(unittest.TestCase):
    def test_each_model_reports_only_selected_inputs(self):
        base = ["customer_state", "purchase_month", "purchase_weekday", "purchase_hour"]
        cart = ["item_count", "item_price_total", "freight_total", "seller_count"]
        promise = ["promised_calendar_days"]
        expected = {
            "purchase_time_location": base,
            "purchase_time_plus_promise_provisional": base + promise,
            "purchase_time_cart_promise_provisional": base + cart + promise,
        }
        self.assertEqual({n: selected_columns(make_model(n)) for n in MODELS}, expected)

    def test_invalid_selectors_are_rejected(self):
        for indices in ([0, 0], [-1], [9], [True], []):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                model = make_model(MODELS[0])
                model.named_steps["preprocess"].transformers[0][2][:] = indices
                selected_columns(model)

    def test_historical_duplicate_key_is_preserved(self):
        self.assertEqual(configuration_fingerprint({}),
                         "c56cba6a25d06ac3c993978cfeb2042bc2873f35a7bddc8604b57e6f2fee7198")

    def test_fixed_model_set_and_sources(self):
        self.assertEqual(len(MODELS), 3)
        self.assertEqual(len(SOURCE_FILES), 3)

    def test_fingerprint_deterministic_and_changes_with_data(self):
        a = {"orders.csv": {"sha256": "abc", "size_bytes": 3}}
        b = {"orders.csv": {"sha256": "def", "size_bytes": 3}}
        self.assertEqual(configuration_fingerprint(a), configuration_fingerprint(a))
        self.assertNotEqual(configuration_fingerprint(a), configuration_fingerprint(b))

    def test_manifest_checks_required_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                source_manifest(folder)
            for source in SOURCE_FILES:
                (Path(folder) / source).write_text("example", encoding="utf-8")
            manifest = source_manifest(folder)
            self.assertEqual(set(manifest), set(SOURCE_FILES))
            self.assertEqual(len(manifest[SOURCE_FILES[0]]["sha256"]), 64)

    def test_fold_maturity_and_fixed_gap(self):
        start = datetime(2018, 3, 1)
        cases = [
            (start - timedelta(days=70), start - timedelta(days=20), (), 0),
            (start - timedelta(days=60), start - timedelta(days=5), (), 1),
            (start - timedelta(days=50), start + timedelta(days=1), (), 1),
            (start - timedelta(days=20), start - timedelta(days=1), (), 0),
            (start + timedelta(days=1), start + timedelta(days=8), (), 1),
        ]
        with self.assertRaises(ValueError):
            prepare_folds(cases, months=("2018-03",))
        # Fixed folds need at least 100 observations; test refusal instead
        # of changing the prescribed historical validation months.
        with self.assertRaises(ValueError):
            prepare_folds(cases)


if __name__ == "__main__":
    unittest.main()
