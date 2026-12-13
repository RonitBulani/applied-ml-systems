import unittest
from datetime import datetime, timezone
from audit_nyc311_labels_v2 import classify_v2, duration_hours

OBSERVED = datetime(2026, 12, 1, 15, 0, tzinfo=timezone.utc)


class NYC311V2LabelTests(unittest.TestCase):
    def row(self, **changes):
        row = {"created_date": "2026-09-01T00:00:00", "closed_date": "2026-09-02T00:00:00", "status": "Closed"}
        row.update(changes)
        return row

    def test_within(self):
        self.assertEqual(classify_v2(self.row(), OBSERVED)[0], "confirmed_within_72h")

    def test_over(self):
        self.assertEqual(classify_v2(self.row(closed_date="2026-09-05T00:00:01"), OBSERVED)[0], "confirmed_over_72h")

    def test_exact_boundary(self):
        self.assertEqual(classify_v2(self.row(closed_date="2026-09-04T00:00:00"), OBSERVED)[0], "confirmed_within_72h")

    def test_reverse(self):
        self.assertEqual(classify_v2(self.row(closed_date="2026-08-31T00:00:00"), OBSERVED)[0], "unknown")

    def test_unparseable(self):
        self.assertEqual(classify_v2(self.row(closed_date="invalid"), OBSERVED)[0], "unknown")

    def test_nonclosed_with_closed_date(self):
        self.assertEqual(classify_v2(self.row(status="In Progress"), OBSERVED)[0], "unknown")

    def test_closed_missing_date(self):
        self.assertEqual(classify_v2(self.row(closed_date=None), OBSERVED)[0], "unknown")

    def test_old_open_is_only_assumed(self):
        self.assertEqual(classify_v2(self.row(status="Open", closed_date=None), OBSERVED)[0], "assumed_over_72h")

    def test_recent_open_unknown(self):
        self.assertEqual(classify_v2(self.row(created_date="2026-11-30T00:00:00", status="Open", closed_date=None), OBSERVED)[0], "unknown")

    def test_mixed_offset_rejected_for_closure(self):
        self.assertEqual(classify_v2(self.row(closed_date="2026-09-05T00:00:00+00:00"), OBSERVED)[1], "mixed_timestamp_conventions")

    def test_offset_aware_duration_normalized(self):
        a = datetime.fromisoformat("2026-09-01T00:00:00-04:00")
        b = datetime.fromisoformat("2026-09-01T06:00:00-02:00")
        self.assertEqual(duration_hours(a, b), 4)

    def test_future_closed_date(self):
        self.assertEqual(classify_v2(self.row(closed_date="2026-12-04T00:00:00"), OBSERVED)[0], "unknown")

    def test_missing_creation(self):
        self.assertEqual(classify_v2(self.row(created_date=None), OBSERVED)[0], "unknown")


if __name__ == "__main__":
    unittest.main()
