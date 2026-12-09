import unittest
from datetime import datetime, timedelta

import numpy as np

from train_olist_baseline import score, split_indices


class OlistBaselineTests(unittest.TestCase):
    def test_split_keeps_same_timestamp_together(self):
        start = datetime(2017, 1, 1)
        cases = [
            (start + timedelta(hours=i // 2), str(i), ("SP", "1", "0", "0"), i % 7 == 0)
            for i in range(200)
        ]
        train, validation, test = split_indices(cases)
        self.assertEqual(len(train) + len(validation) + len(test), len(cases))
        self.assertLess(cases[int(train[-1])][0], cases[int(validation[0])][0])
        self.assertLess(cases[int(validation[-1])][0], cases[int(test[0])][0])

    def test_confusion_matrix_counts(self):
        y = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.8, 0.4, 0.9])
        result = score(y, probabilities, threshold=0.5)
        self.assertEqual(
            (result["tp"], result["fp"], result["tn"], result["fn"]),
            (1, 1, 1, 1),
        )

    def test_unsplittable_timestamps_rejected(self):
        purchase = datetime(2018, 1, 1)
        cases = [
            (purchase, str(i), ("SP", "1", "1", "1"), i % 2)
            for i in range(120)
        ]
        with self.assertRaises(ValueError):
            split_indices(cases)


if __name__ == "__main__":
    unittest.main()
