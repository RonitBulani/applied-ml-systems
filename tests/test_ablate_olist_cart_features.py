import unittest

import numpy as np

from ablate_olist_cart_features import VARIANTS, feature_positions, make_model


class OlistCartAblationTests(unittest.TestCase):
    def test_cart_feature_positions(self):
        self.assertEqual(feature_positions(("item_count",)), [4])
        self.assertEqual(feature_positions(("freight_total", "seller_count")), [6, 7])

    def test_reject_unknown_feature(self):
        with self.assertRaises(ValueError):
            feature_positions(("actual_delivery_date",))

    def test_all_expected_variants(self):
        self.assertEqual(len(VARIANTS), 7)
        self.assertEqual(len(VARIANTS["plus_all_cart"]), 4)

    def test_each_variant_fits_with_eight_columns(self):
        x = np.array([
            ["SP", "1", "2", "3", 0.69, 4.61, 2.30, 0.69],
            ["RJ", "2", "3", "4", 1.10, 5.10, 3.20, 0.69],
            ["SP", "2", "2", "5", 1.39, 4.20, 1.90, 1.10],
            ["MG", "3", "6", "5", 0.69, 6.20, 4.10, 0.69],
        ], dtype=object)
        y = np.array([0, 1, 0, 1])
        for name in VARIANTS:
            with self.subTest(variant=name):
                estimator = make_model(name)
                estimator.fit(x, y)
                probs = estimator.predict_proba(x)[:, 1]
                self.assertEqual(probs.shape, (4,))
                self.assertTrue(np.all((probs >= 0) & (probs <= 1)))


if __name__ == "__main__":
    unittest.main()
