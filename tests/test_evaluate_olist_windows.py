import unittest
from datetime import datetime

from evaluate_olist_windows import fold_boundaries, fold_indices


class OlistWindowTests(unittest.TestCase):
    def test_year_boundary(self):
        start, end, cutoff = fold_boundaries("2017-12", 45)
        self.assertEqual(end, datetime(2018, 1, 1))
        self.assertEqual(start, datetime(2017, 12, 1))
        self.assertLess(cutoff, start)

    def test_no_future_labels_in_training(self):
        cases = [
            (datetime(2018, 1, 1), datetime(2018, 2, 1), (), 0),
            (datetime(2018, 1, 1), datetime(2018, 4, 1), (), 1),
            (datetime(2018, 3, 4), datetime(2018, 3, 20), (), 0),
            (datetime(2018, 4, 8), datetime(2018, 4, 30), (), 1),
        ]
        train, valid = fold_indices(cases, "2018-04")
        self.assertEqual(train, [0])
        self.assertEqual(valid, [3])

    def test_validation_is_one_calendar_month(self):
        cases = [
            (datetime(2017, 8, 1), datetime(2017, 8, 8), (), 0),
            (datetime(2017, 9, 1), datetime(2017, 9, 3), (), 1),
            (datetime(2017, 9, 30), datetime(2017, 10, 2), (), 0),
            (datetime(2017, 10, 1), datetime(2017, 10, 3), (), 0),
        ]
        _, valid = fold_indices(cases, "2017-09")
        self.assertEqual(valid, [1, 2])


if __name__ == "__main__":
    unittest.main()
