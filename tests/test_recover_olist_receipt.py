import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import recover_olist_receipt as recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "trial.sqlite"
        self.db.touch()
        self.path = self.root / "receipt.json"
        self.target = self.root / "receipt.json.recovery.json"

    def test_valid_json_requires_audit(self):
        self.path.write_bytes(b'{"run_ids":{}}')
        with self.assertRaisesRegex(ValueError, "Audit"):
            recovery.original_state(self.path)

    def test_missing_and_malformed_differ(self):
        self.assertEqual(recovery.original_state(self.path), ("missing", None))
        self.path.write_bytes(b"{")
        state, checksum = recovery.original_state(self.path)
        self.assertEqual(state, "unreadable_json")
        self.assertEqual(len(checksum), 64)

    def test_never_replace_candidate(self):
        recovery.publish(self.target, {"value": 1})
        saved = self.target.read_bytes()
        with self.assertRaises(FileExistsError):
            recovery.publish(self.target, {"value": 2})
        self.assertEqual(saved, self.target.read_bytes())

    def test_partial_write_never_published(self):
        with self.assertRaises(ValueError):
            recovery.publish(self.target, {"invalid": float("nan")})
        self.assertFalse(self.target.exists())

    def test_incomplete_sets_blocked(self):
        with patch.object(recovery, "inventory", return_value=("active", [])):
            with self.assertRaisesRegex(ValueError, "NO_MATCHING_TAGS"):
                recovery.recover(self.db, self.path, self.root, "a"*64, write_candidate=True)
        self.assertFalse(self.target.exists())

    def test_receipt_arriving_during_check(self):
        def change(*args):
            self.path.write_bytes(b"{")
            return "EVIDENCE_MATCH"

        with patch.object(recovery, "reconstruct", return_value={}), \
             patch.object(recovery, "verify", side_effect=change):
            with self.assertRaisesRegex(ValueError, "changed"):
                recovery.recover(self.db, self.path, self.root, "a"*64, write_candidate=True)
        self.assertFalse(self.target.exists())
