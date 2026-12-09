import unittest
from datetime import datetime

from diagnose_olist_drift import band, cohort_for, promised_days, summarize


class OlistDriftTests(unittest.TestCase):
    def test_promise_bands(self):
        self.assertEqual([band(x) for x in (-1, 0, 7, 8, 14, 15, 21, 22, 30, 31)],
                         ["invalid", "00-07", "00-07", "08-14", "08-14",
                          "15-21", "15-21", "22-30", "22-30", "31+"])

    def test_promise_uses_calendar_days(self):
        self.assertEqual(promised_days(datetime(2018, 1, 1, 23, 0),
                                       datetime(2018, 1, 2, 0, 0)), 1)

    def test_cohort_uses_fixed_boundaries(self):
        self.assertEqual(cohort_for(datetime(2018, 4, 15, 20, 12, 35)), "train")
        self.assertEqual(cohort_for(datetime(2018, 6, 21, 8, 29, 29)), "validation")
        self.assertEqual(cohort_for(datetime(2018, 6, 21, 8, 29, 30)), "test")

    def test_rates_are_computed_from_counts(self):
        result = summarize({"a": [10, 2], "b": [5, 0]})
        self.assertEqual(result["a"]["late_rate"], 0.2)
        self.assertEqual(result["b"]["orders"], 5)
        self.assertAlmostEqual(result["a"]["share"], 10/15, places=5)


if __name__ == "__main__":
    unittest.main()
