import unittest
from datetime import datetime, timedelta
from audit_collected_nyc311 import classify

NOW = datetime(2026, 12, 1)

class AuditLabelTests(unittest.TestCase):
    def row(self, **kwargs):
        return dict({'created_date':'2025-09-01T00:00:00.000', 'status':'Closed',
                'closed_date':'2025-09-02T00:00:00.000'}, **kwargs)

    def test_on_time(self):
        self.assertEqual(classify(self.row(), NOW)[0], 'within_72h')

    def test_late(self):
        self.assertEqual(classify(self.row(closed_date='2025-09-05T00:00:00.000'), NOW)[0], 'over_72h')

    def test_reverse(self):
        self.assertEqual(classify(self.row(closed_date='2025-08-31T00:00:00.000'), NOW)[0], 'unknown')

    def test_closed_missing_date(self):
        self.assertEqual(classify(self.row(closed_date=None), NOW)[0], 'unknown')

    def test_old_open_breach(self):
        self.assertEqual(classify(self.row(status='Open', closed_date=None), NOW)[0], 'over_72h')

    def test_recent_open_unknown(self):
        self.assertEqual(classify(self.row(created_date='2026-11-30T00:00:00.000', status='Open', closed_date=None), NOW)[0], 'unknown')

    def test_inconsistent_status(self):
        self.assertEqual(classify(self.row(status='In Progress'), NOW)[0], 'unknown')

    def test_future_closed(self):
        self.assertEqual(classify(self.row(closed_date='2026-12-02T00:00:00.000'), NOW)[0], 'unknown')

if __name__ == '__main__':
    unittest.main()
