import unittest
from datetime import datetime, timedelta
from evaluate_olist_rolling_origin_v3 import HISTORIES, MONTHS, indices, run


class RollingOriginTests(unittest.TestCase):
    def setUp(self):
        # Synthetic order cohorts; full integration against real data is separate.
        t = lambda s: datetime.fromisoformat(s)
        self.cases = [
            (t('2017-01-01'), t('2017-01-20'), ('a',), 0),
            (t('2017-02-01'), t('2017-02-20'), ('b',), 1),
            (t('2017-04-01'), t('2017-04-15'), ('c',), 0),
            (t('2017-07-01'), t('2017-07-20'), ('d',), 1),
            (t('2017-08-01'), t('2017-08-10'), ('e',), 0),
            (t('2017-09-01'), t('2017-09-20'), ('f',), 1),
        ]

    def test_expanding_respects_gap(self):
        tr, va, start, cutoff, lower = indices(self.cases, '2017-09', 'expanding')
        self.assertEqual(tr, [0, 1, 2, 3])
        self.assertEqual(va, [5])
        self.assertIsNone(lower)
        self.assertEqual(cutoff, start - timedelta(days=45))

    def test_rolling_180_limit(self):
        tr, _, _, cutoff, lower = indices(self.cases, '2017-09', 'rolling_180d')
        self.assertEqual(lower, cutoff - timedelta(days=180))
        self.assertEqual(tr, [1, 2, 3])

    def test_rolling_365_limit(self):
        tr, _, _, _, _ = indices(self.cases, '2017-09', 'rolling_365d')
        self.assertEqual(tr, [0, 1, 2, 3])

    def test_late_delivered_excluded(self):
        cases = list(self.cases)
        a = list(cases[2]); a[1] = datetime(2017, 9, 2); cases[2] = tuple(a)
        tr, _, _, _, _ = indices(cases, '2017-09', 'expanding')
        self.assertNotIn(2, tr)

    def test_validation_is_purchase_window(self):
        tr, va, _, _, _ = indices(self.cases, '2017-09', 'expanding')
        self.assertEqual(va, [5])
        self.assertNotIn(4, tr)

    def test_bad_month_refused(self):
        with self.assertRaises(ValueError):
            indices(self.cases, '2018-06', 'expanding')

    def test_bad_history_refused(self):
        with self.assertRaises(ValueError):
            indices(self.cases, '2017-09', 'rolling_90d')

    def test_gap_change_refused(self):
        with self.assertRaises(ValueError):
            indices(self.cases, '2017-09', 'expanding', gap_days=0)

    def test_months_and_histories_fixed(self):
        self.assertEqual(len(MONTHS), 9)
        self.assertEqual(len(HISTORIES), 3)

    def test_run_requires_prespecified_months(self):
        with self.assertRaises(ValueError):
            run('unused', months=('2017-09',))


if __name__ == '__main__':
    unittest.main()
