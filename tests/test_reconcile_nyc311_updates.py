import json
import sqlite3
from contextlib import closing
from contextlib import closing
import tempfile
import unittest
from pathlib import Path

from collect_nyc311_updates import run
from reconcile_nyc311_updates import reconcile


START = "2026-12-10T00:00:00"
END = "2026-12-11T00:00:00"


def record(key, status="Closed", updated="2026-12-10T01:00:00"):
    return {
        ":id": "row-" + key,
        ":updated_at": updated,
        "unique_key": key,
        "created_date": "2025-09-01T00:00:00",
        "status": status,
    }


def collect(base, name, rows):
    folder = base / name
    result = run(START, END, folder, max_rows=10, page_size=5,
                 getter=lambda p: rows[int(p["$offset"]):int(p["$offset"])+int(p["$limit"])])
    assert result["exhausted"]
    return folder


class ReconciliationTests(unittest.TestCase):
    def test_idempotency_and_revision_history(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            db = base / "state.sqlite"
            first = collect(base, "first", [record("1")])
            dry = reconcile(first, db)
            self.assertFalse(dry["writes"])
            self.assertFalse(db.exists())
            one = reconcile(first, db, execute=True)
            self.assertEqual((one["new"], one["changed"]), (1, 0))
            repeat = reconcile(first, db, execute=True)
            self.assertTrue(repeat["already_applied"])
            self.assertFalse(repeat["checkpoint_promoted"])
            later = collect(base, "later", [record("1", "In Progress", "2026-12-10T02:00:00")])
            two = reconcile(later, db, execute=True)
            self.assertEqual((two["new"], two["changed"]), (0, 1))
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM revisions").fetchone()[0], 2)
                current = con.execute("SELECT payload_json FROM current_requests WHERE request_id='1'").fetchone()[0]
                self.assertEqual(json.loads(current)["status"], "In Progress")

    def test_capped_batches_are_not_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            folder = base / "capped"
            run(START, END, folder, max_rows=1, page_size=1,
                getter=lambda p: [record("1")])
            result = reconcile(folder, base / "db.sqlite", execute=True)
            self.assertTrue(result["capped"])
            self.assertFalse(result["checkpoint_promoted"])
            with closing(sqlite3.connect(base / "db.sqlite")) as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM applied_batches").fetchone()[0], 1)

    def test_tampered_page_rejected_before_database_write(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            folder = collect(base, "first", [record("1")])
            with (folder / "page_00000.jsonl").open("ab") as f:
                f.write(b"\n")
            db = base / "db.sqlite"
            with self.assertRaises(ValueError):
                reconcile(folder, db, execute=True)
            self.assertFalse(db.exists())

    def test_stale_update_does_not_overwrite_current(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            db = base / "db.sqlite"
            recent = collect(base, "recent", [record("1", "Closed", "2026-12-10T03:00:00")])
            old = collect(base, "old", [record("1", "Pending", "2026-12-10T01:00:00")])
            reconcile(recent, db, execute=True)
            result = reconcile(old, db, execute=True)
            self.assertEqual(result["stale"], 1)
            with closing(sqlite3.connect(db)) as con:
                current = con.execute("SELECT payload_json FROM current_requests").fetchone()[0]
                self.assertEqual(json.loads(current)["status"], "Closed")

    def test_conflicting_equal_timestamp_rolls_back(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            db = base / "db.sqlite"
            first = collect(base, "first", [record("1")])
            conflicting = collect(base, "conflicting", [record("1", "Pending")])
            reconcile(first, db, execute=True)
            with self.assertRaisesRegex(ValueError, "Conflicting payload"):
                reconcile(conflicting, db, execute=True)
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute("SELECT COUNT(*) FROM revisions").fetchone()[0], 1)
                self.assertEqual(con.execute("SELECT COUNT(*) FROM applied_batches").fetchone()[0], 1)

    def test_guarded_bootstrap_and_contiguous_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            db = base / "checkpoints.sqlite"
            first = collect(base, "first", [record("1")])
            with self.assertRaisesRegex(ValueError, "acknowledgement"):
                reconcile(first, db, execute=True, advance_checkpoint=True,
                          bootstrap_checkpoint=True)
            self.assertFalse(db.exists())
            with self.assertRaisesRegex(ValueError, "First checkpoint"):
                reconcile(first, db, execute=True, advance_checkpoint=True,
                          accept_offset_risk=True)
            result = reconcile(first, db, execute=True, advance_checkpoint=True,
                               bootstrap_checkpoint=True, accept_offset_risk=True)
            self.assertTrue(result["checkpoint_promoted"])
            self.assertEqual(result["checkpoint_value"], END)
            with closing(sqlite3.connect(db)) as con:
                checkpoint = con.execute(
                    "SELECT end_exclusive FROM update_checkpoint").fetchone()[0]
                self.assertEqual(checkpoint, END)

    def test_capped_run_cannot_advance_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            folder = base / "capped"
            run(START, END, folder, max_rows=1, page_size=1,
                getter=lambda p: [record("1")])
            db = base / "checkpoints.sqlite"
            with self.assertRaisesRegex(ValueError, "incomplete or capped"):
                reconcile(folder, db, execute=True, advance_checkpoint=True,
                          bootstrap_checkpoint=True, accept_offset_risk=True)
            self.assertFalse(db.exists())

    def test_replayed_batch_can_promote_if_previously_applied(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            db = base / "checkpoints.sqlite"
            first = collect(base, "first", [record("1")])
            reconcile(first, db, execute=True)
            result = reconcile(first, db, execute=True, advance_checkpoint=True,
                               bootstrap_checkpoint=True, accept_offset_risk=True)
            self.assertTrue(result["already_applied"])
            self.assertTrue(result["checkpoint_promoted"])
            self.assertEqual(result["new"], 0)

    def test_no_gap_or_regression_in_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            db = base / "checkpoints.sqlite"
            first = collect(base, "first", [record("1")])
            reconcile(first, db, execute=True, advance_checkpoint=True,
                      bootstrap_checkpoint=True, accept_offset_risk=True)
            with self.assertRaisesRegex(ValueError, "strictly forwards"):
                reconcile(first, db, execute=True, advance_checkpoint=True,
                          accept_offset_risk=True)
            shifted = collect(base, "shifted", [record("2")])
            manifest = shifted / "manifest.json"
            obj = json.loads(manifest.read_text())
            obj["start_inclusive"] = "2026-12-12T00:00:00"
            obj["end_exclusive"] = "2026-12-13T00:00:00"
            obj["checkpoint_proposal"] = obj["end_exclusive"]
            manifest.write_text(json.dumps(obj))
            # The record is now outside the altered interval; integrity
            # validation rejects it before checkpoint continuity is checked.
            with self.assertRaisesRegex(ValueError, "outside manifest interval"):
                reconcile(shifted, db, execute=True, advance_checkpoint=True,
                          accept_offset_risk=True)
            with closing(sqlite3.connect(db)) as con:
                self.assertEqual(con.execute(
                    "SELECT end_exclusive FROM update_checkpoint").fetchone()[0], END)


if __name__ == "__main__":
    unittest.main()
