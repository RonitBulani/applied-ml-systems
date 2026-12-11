import unittest
from datetime import datetime, timedelta

from evaluate_olist_gap_sensitivity import GAPS, cohort_accounting


class OlistGapSensitivityTests(unittest.TestCase):
    def test_expected_gap_policies(self):
        self.assertEqual(GAPS, (0, 30, 45))

    def test_gap_excludes_only_matured_prior_purchases(self):
        start = datetime(2018, 3, 1)
        cases = [
            (start - timedelta(days=60), start - timedelta(days=46), (), 0),
            (start - timedelta(days=40), start - timedelta(days=15), (), 0),
            (start - timedelta(days=20), start - timedelta(days=5), (), 1),
            (start - timedelta(days=50), start + timedelta(days=2), (), 1),
            (start + timedelta(days=2), start + timedelta(days=9), (), 0),
        ]
        train0, val0, mature0, lost0 = cohort_accounting(cases, "2018-03", 0)
        train30, val30, mature30, lost30 = cohort_accounting(cases, "2018-03", 30)
        train45, val45, mature45, lost45 = cohort_accounting(cases, "2018-03", 45)
        self.assertEqual(train0, [0, 1, 2])
        self.assertEqual(train30, [0, 1])
        self.assertEqual(train45, [0])
        self.assertEqual(val0, [4])
        self.assertEqual(val0, val30)
        self.assertEqual(val0, val45)
        self.assertEqual((mature0, mature30, mature45), (3, 3, 3))
        self.assertEqual((lost0, lost30, lost45), (0, 1, 2))

    def test_future_outcomes_never_train_even_without_gap(self):
        start = datetime(2018, 3, 1)
        cases = [
            (start - timedelta(days=50), start + timedelta(days=1), (), 1),
            (start - timedelta(days=3), start - timedelta(days=1), (), 0),
            (start + timedelta(days=1), start + timedelta(days=4), (), 1),
        ]
        train, valid, matured, lost = cohort_accounting(cases, "2018-03", 0)
        self.assertEqual(train, [1])
        self.assertEqual(valid, [2])
        self.assertEqual(matured, 1)
        self.assertEqual(lost, 0)


if __name__ == "__main__":
    unittest.main()
