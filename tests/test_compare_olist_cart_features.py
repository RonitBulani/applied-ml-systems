import unittest

import numpy as np

from compare_olist_cart_features import models, nonnegative_number


class OlistCartComparisonTests(unittest.TestCase):
    def test_numeric_parser(self):
        self.assertEqual(nonnegative_number("12.30", "price"), 12.3)
        with self.assertRaises(ValueError):
            nonnegative_number("-2", "price")
        with self.assertRaises(ValueError):
            nonnegative_number("NaN", "price")

    def test_models_accept_baseline_and_expanded_columns(self):
        x = np.array([
            ["SP", "1", "2", "3", 0.69, 4.61, 2.3, 0.69],
            ["RJ", "2", "3", "4", 1.10, 5.10, 3.2, 0.69],
            ["SP", "2", "2", "5", 1.39, 4.20, 1.9, 1.10],
            ["MG", "3", "6", "5", 0.69, 6.20, 4.1, 0.69],
        ], dtype=object)
        y = np.array([0, 1, 0, 1])
        for model in models().values():
            with self.subTest(model=type(model).__name__):
                model.fit(x, y)
                probabilities = model.predict_proba(x)[:, 1]
                self.assertEqual(len(probabilities), 4)
                self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))


if __name__ == "__main__":
    unittest.main()
