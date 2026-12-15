import tempfile
import unittest
from pathlib import Path

from audit_olist_runs import MODELS, classify, inventory


class RunInventoryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(model=name, parameter=name, status="FINISHED",
                          origin="actual_training", lifecycle="active") for name in MODELS]

    def test_missing_database_is_never_created(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "absent.db"
            with self.assertRaises(FileNotFoundError):
                inventory(path, "test", "a" * 64)
            self.assertFalse(path.exists())

    def test_full_partial_and_empty(self):
        self.assertEqual(classify("active", self.rows), "FINISHED_SET")
        self.assertEqual(classify("active", self.rows[:1]), "PARTIAL_SET")
        self.assertEqual(classify("active", []), "NO_MATCHING_TAGS")

    def test_duplicate(self):
        self.assertEqual(classify("active", self.rows + self.rows[:1]), "DUPLICATE_VARIANT")

    def test_nonterminal_or_failed(self):
        for status in ("RUNNING", "FAILED", "KILLED", None):
            self.rows[0]["status"] = status
            self.assertEqual(classify("active", self.rows), "UNFINISHED_RUN")

    def test_deleted(self):
        self.assertEqual(classify("deleted", self.rows), "EXPERIMENT_INACTIVE")
        self.rows[0]["lifecycle"] = "deleted"
        self.assertEqual(classify("active", self.rows), "INACTIVE_RUN")

    def test_conflicting_metadata(self):
        for key in ("parameter", "origin", "model"):
            with self.subTest(key=key):
                rows = [dict(self.rows[0], **{key: "unexpected"})]
                self.assertEqual(classify("active", rows), "METADATA_CONFLICT")
