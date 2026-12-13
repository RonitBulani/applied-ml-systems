"""Focused deterministic replay, revision and mutable-pagination experiments."""
import sqlite3
from contextlib import closing
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from collect_nyc311_updates import run
from reconcile_nyc311_updates import reconcile
from plan_nyc311_update_window import plan

START = "2026-12-10T00:00:00"
END = "2026-12-11T00:00:00"


def record(key, *, status="Open", updated="2026-12-10T01:00:00"):
    return {
        ":id": "row" + str(key),
        ":updated_at": updated,
        "unique_key": str(key),
        "created_date": "2026-12-09T00:00:00",
        "status": status,
    }


def collect(root, name, rows, *, max_rows=20, page_size=2):
    folder = root / name
    run(START, END, folder, page_size=page_size, max_rows=max_rows,
        getter=lambda q: rows[int(q["$offset"]):int(q["$offset"]) + int(q["$limit"])])
    return folder


class OverlapReplayExperiments(unittest.TestCase):
    def test_repeating_batch_does_not_add_revisions(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "state.sqlite"
            a = collect(root, "initial", [record("1"), record("2")])
            first = reconcile(a, db, execute=True)
            again = reconcile(a, db, execute=True)
            self.assertEqual(first["new"], 2)
            self.assertTrue(again["already_applied"])
            self.assertFalse(again["writes"])
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(conn.execute("SELECT count(*) FROM revisions").fetchone()[0], 2)
                self.assertEqual(conn.execute("SELECT count(*) FROM current_requests").fetchone()[0], 2)

    def test_overlap_replays_unchanged_and_tracks_real_revision(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "state.sqlite"
            initial = collect(root, "initial", [record("1"), record("2")])
            reconcile(initial, db, execute=True, advance_checkpoint=True,
                      bootstrap_checkpoint=True, accept_offset_risk=True)
            proposed = plan(db, end="2026-12-11T12:00:00",
                            overlap_hours=24, max_window_hours=48)
            self.assertEqual(proposed["start_inclusive"], START)
            self.assertEqual(proposed["previous_checkpoint"], END)
            self.assertFalse(proposed["checkpoint_promoted"])
            replay = collect(root, "replay", [
                record("1"), record("2", status="Closed",
                                    updated="2026-12-10T02:00:00")
            ])
            result = reconcile(replay, db, execute=True)
            self.assertEqual((result["unchanged"], result["changed"]), (1, 1))
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(conn.execute("SELECT count(*) FROM current_requests").fetchone()[0], 2)
                self.assertEqual(conn.execute("SELECT count(*) FROM revisions").fetchone()[0], 3)

    def test_mutation_between_offset_pages_can_skip_record(self):
        """Demonstrate missed D after a removal/reorder ahead of offset 2."""
        source = [record("A"), record("B"), record("C"), record("D")]
        def changing_api(q):
            offset = int(q["$offset"])
            limit = int(q["$limit"])
            if offset:
                # One row disappears/moves out of the update range before page 2.
                # Offset now skips the record that shifted into the previous page.
                return [record("B"), record("C"), record("D")][offset:offset+limit]
            return source[offset:offset+limit]
        with tempfile.TemporaryDirectory() as td:
            first = run(START, END, Path(td)/"unstable", page_size=2,
                        max_rows=10, getter=changing_api)
            self.assertTrue(first["exhausted"])
            self.assertEqual(first["records"], 3)
            # B and C and D exist after the update, but C is absent in the collection.
            # The example establishes that no duplicate-removal layer can recover C.
            import json
            saved = []
            for page in first["pages"]:
                saved.extend(json.loads(x)["unique_key"] for x in
                             (Path(td)/"unstable"/page["file"]).read_text().splitlines())
            self.assertEqual(saved, ["A", "B", "D"])
            self.assertNotIn("C", saved)

    def test_overlapping_replay_recovers_record_skipped_by_mutating_offset_pages(self):
        """A bounded overlap repairs a missed row after the source stabilises.

        This is a deterministic counterexample/recovery experiment, not proof
        that a finite overlap always captures all real-world source changes.
        """
        source_before = [record("A"), record("B"), record("C"), record("D")]
        source_after = [record("B"), record("C"), record("D")]

        def mutating_api(params):
            offset, limit = int(params["$offset"]), int(params["$limit"])
            rows = source_before if offset == 0 else source_after
            return rows[offset:offset + limit]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root / "state.sqlite"
            first_dir = root / "unstable"
            first_manifest = run(START, END, first_dir, page_size=2,
                                 max_rows=10, getter=mutating_api)
            self.assertEqual(first_manifest["records"], 3)
            self.assertTrue(first_manifest["exhausted"])

            # Model the previous (explicit, risk-acknowledged) operational
            # watermark. No unseen rows can be deduplicated into existence.
            initial = reconcile(first_dir, db, execute=True,
                                advance_checkpoint=True,
                                bootstrap_checkpoint=True,
                                accept_offset_risk=True)
            self.assertEqual(initial["new"], 3)
            window = plan(db, end="2026-12-11T12:00:00",
                          overlap_hours=24, max_window_hours=48)
            self.assertEqual(window["start_inclusive"], START)

            replay_dir = collect(root, "stable_replay", source_after)
            replay = reconcile(replay_dir, db, execute=True)
            self.assertEqual((replay["new"], replay["unchanged"], replay["changed"]),
                             (1, 2, 0))
            self.assertFalse(replay["checkpoint_promoted"])
            with closing(sqlite3.connect(db)) as conn:
                current = {r[0] for r in conn.execute(
                    "SELECT request_id FROM current_requests")}
                revision_count = conn.execute(
                    "SELECT count(*) FROM revisions").fetchone()[0]
                watermark = conn.execute(
                    "SELECT end_exclusive FROM update_checkpoint").fetchone()[0]
            self.assertEqual(current, {"A", "B", "C", "D"})
            self.assertEqual(revision_count, 4)
            self.assertEqual(watermark, END)

            # A second stable replay remains idempotent, even if its immutable
            # manifest differs from the first replay (a new collection).
            another = collect(root, "stable_replay_again", source_after)
            repeated = reconcile(another, db, execute=True)
            self.assertEqual((repeated["new"], repeated["changed"], repeated["unchanged"]),
                             (0, 0, 3))
            with closing(sqlite3.connect(db)) as conn:
                self.assertEqual(conn.execute(
                    "SELECT count(*) FROM revisions").fetchone()[0], 4)

    def test_overlap_planner_refuses_missing_or_excessive_window(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db = root/"missing.sqlite"
            with self.assertRaises(FileNotFoundError):
                plan(db, end="2026-12-11T12:00:00")
            a = collect(root, "initial", [record("1")])
            reconcile(a, db, execute=True, advance_checkpoint=True,
                      bootstrap_checkpoint=True, accept_offset_risk=True)
            with self.assertRaisesRegex(ValueError, "too large"):
                plan(db, end="2026-12-20T00:00:00")
            with self.assertRaisesRegex(ValueError, "later"):
                plan(db, end=END)


if __name__ == "__main__":
    unittest.main()
