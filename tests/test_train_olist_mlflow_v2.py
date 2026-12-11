import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

from train_olist_mlflow_v2 import (
    MODELS, SOURCE_FILES, configuration_fingerprint, prepare_folds,
    sha256_file, source_manifest,
)


class OlistMlflowV2Tests(unittest.TestCase):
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
