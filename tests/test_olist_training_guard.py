import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import train_olist_mlflow_v2 as training


class TrainingGuardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.db = Path(folder.name) / "tracking.db"
        self.db.touch()

    def test_missing_database(self):
        self.db.unlink()
        with self.assertRaisesRegex(ValueError, "not found"):
            with training.training_guard(self.db):
                self.fail("Missing database accepted")
        self.assertEqual(list(self.db.parent.iterdir()), [])

    def test_busy_before_training(self):
        with training.training_guard(self.db), patch.object(training, "_train_locked") as fit:
            with self.assertRaisesRegex(ValueError, "already in progress"):
                training.train_and_record(self.db.parent, self.db, self.db.with_suffix(".json"))
            fit.assert_not_called()

    def test_independent_databases_and_tracking_writes(self):
        other = self.db.with_name("other.db")
        other.touch()
        with training.training_guard(self.db), training.training_guard(other):
            con = sqlite3.connect(self.db, timeout=0)
            try:
                con.execute("CREATE TABLE probe (id INTEGER)")
            finally:
                con.close()

    def test_exception_releases_guard(self):
        with self.assertRaises(InterruptedError):
            with training.training_guard(self.db):
                raise InterruptedError()
        with training.training_guard(self.db):
            self.assertEqual(self.db.read_bytes(), b"")

    def test_process_termination_releases_guard(self):
        script = """
import sqlite3, sys, time
db = sqlite3.connect(sys.argv[1], timeout=0)
db.execute('BEGIN IMMEDIATE')
print('locked', flush=True)
time.sleep(30)
"""
        path = self.db.with_name(self.db.name + ".olist-lock.sqlite")
        with subprocess.Popen([sys.executable, "-I", "-B", "-c", script, str(path)],
                              stdout=subprocess.PIPE, text=True) as child:
            try:
                self.assertEqual(child.stdout.readline().strip(), "locked")
                with self.assertRaisesRegex(ValueError, "already in progress"):
                    with training.training_guard(self.db):
                        self.fail("Second writer admitted")
            finally:
                child.kill()
                child.wait(timeout=10)
        # Process exit and filesystem lock release need not be observed at
        # the same instant on Windows. Keep the production guard fail-fast;
        # allow a bounded wait only in this process-recovery assertion.
        deadline = time.monotonic() + 5
        while True:
            try:
                with training.training_guard(self.db):
                    self.assertEqual(self.db.read_bytes(), b"")
                break
            except ValueError as exc:
                if (str(exc) != "Olist training already in progress for this database"
                        or time.monotonic() >= deadline):
                    raise
                time.sleep(0.05)
