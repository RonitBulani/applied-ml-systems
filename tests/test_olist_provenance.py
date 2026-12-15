import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import olist_provenance as op


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in op.SOURCES:
            path = self.root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"# synthetic\n")

    def test_archive_without_git(self):
        with patch.object(op.subprocess, "run", side_effect=FileNotFoundError):
            record = op.capture(self.root)
        self.assertIsNone(record["git_head"])
        self.assertEqual(record["training_sources_state"], "unknown")
        self.assertNotIn(str(self.root), json.dumps(record))
        self.assertEqual(set(record["runtime"]["packages"]), set(op.PACKAGES))

    def test_missing_source_refuses_partial_manifest(self):
        (self.root / op.SOURCES[0]).unlink()
        with self.assertRaises(FileNotFoundError):
            op.capture(self.root)

    def test_runtime_and_source_are_independent(self):
        with patch.object(op, "runtime", return_value={"python": "a"}):
            first = op.capture(self.root)
        with patch.object(op, "runtime", return_value={"python": "b"}):
            second = op.capture(self.root)
        self.assertNotEqual(first["runtime_sha256"], second["runtime_sha256"])
        self.assertEqual(first["source_sha256"], second["source_sha256"])
        self.assertEqual(op.digest({"x": 1, "y": 2}), op.digest({"y": 2, "x": 1}))

    def test_clean_unrelated_edit_and_modified_source(self):
        def git(*args):
            subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)

        git("init", "-q")
        git("add", "--", *op.SOURCES)
        git("-c", "user.name=Test", "-c", "user.email=test@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
        before = op.capture(self.root)
        self.assertEqual(before["training_sources_state"], "clean")
        (self.root / "notes.txt").write_bytes(b"local")
        self.assertEqual(before, op.capture(self.root))
        (self.root / "audit_olist.py").write_bytes(b"# edited\n")
        after = op.capture(self.root)
        self.assertEqual(after["training_sources_state"], "modified")
        self.assertEqual(after["git_head"], before["git_head"])
        self.assertNotEqual(after["source_sha256"], before["source_sha256"])
        git("add", "audit_olist.py")
        self.assertEqual(op.capture(self.root)["training_sources_state"], "modified")
