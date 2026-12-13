import math
import unittest
from evaluate_olist_geo_ablation_v3 import VARIANTS, feature_columns, estimator, summarize
from olist_geo_model_features_v3 import geographic_values


class GeoAblationTests(unittest.TestCase):
    def setUp(self):
        self.customer = {"customer_zip_code_prefix": "01001", "customer_state": "SP"}
        self.sellers = {"a": {"seller_zip_code_prefix": "01002", "seller_state": "SP"},
                        "b": {"seller_zip_code_prefix": "02000", "seller_state": "RJ"}}
        self.centers = {"01001": (-23.55, -46.64), "01002": (-23.55, -46.64),
                        "02000": (-22.90, -43.20)}
        self.states = {"01001": {"SP": 1}, "01002": {"SP": 1}, "02000": {"RJ": 1}}

    def test_zero_distance(self):
        x = geographic_values(self.customer, ["a"], self.sellers, self.centers, self.states, set(), 20)
        self.assertEqual(x, (0.0, 0.0, 0.0, 0.0))

    def test_different_location(self):
        x = geographic_values(self.customer, ["b"], self.sellers, self.centers, self.states, set(), 20)
        self.assertGreater(x[0], 1.0)
        self.assertEqual(x[1:3], (0.0, 0.0))

    def test_farthest_distinct_seller(self):
        single = geographic_values(self.customer, ["b"], self.sellers, self.centers, self.states, set(), 20)
        both = geographic_values(self.customer, ["a", "b", "b"], self.sellers, self.centers, self.states, set(), 20)
        self.assertEqual(single[0], both[0])

    def test_missing_customer_coord(self):
        c = {"customer_zip_code_prefix": "99999", "customer_state": "SP"}
        x = geographic_values(c, ["a"], self.sellers, self.centers, self.states, set(), 20)
        self.assertTrue(math.isnan(x[0]))
        self.assertEqual(x[1], 1.0)

    def test_missing_seller_coord_keeps_order(self):
        s = {"a": self.sellers["a"], "missing": {"seller_zip_code_prefix": "99999", "seller_state": "SP"}}
        x = geographic_values(self.customer, ["a", "missing"], s, self.centers, self.states, set(), 20)
        self.assertTrue(math.isnan(x[0]))
        self.assertEqual(x[1], 1.0)

    def test_flag_unreliable_prefix(self):
        x = geographic_values(self.customer, ["b"], self.sellers, self.centers, self.states, {"02000"}, 20)
        self.assertEqual(x[2], 1.0)

    def test_flag_state_mismatch(self):
        s = {"a": {"seller_zip_code_prefix": "01002", "seller_state": "RJ"}}
        x = geographic_values(self.customer, ["a"], s, self.centers, self.states, set(), 20)
        self.assertEqual(x[2], 1.0)

    def test_reject_unknown_seller(self):
        with self.assertRaises(ValueError):
            geographic_values(self.customer, ["absent"], self.sellers, self.centers, self.states, set(), 20)

    def test_missing_and_invalid_promises(self):
        for p in (-1, float('inf')):
            with self.assertRaises(ValueError):
                geographic_values(self.customer, ["a"], self.sellers, self.centers, self.states, set(), p)

    def test_variants_columns(self):
        self.assertEqual(len(feature_columns(VARIANTS[0])[1]), 5)
        self.assertEqual(len(feature_columns(VARIANTS[3])[1]), 8)
        self.assertEqual(len(feature_columns(VARIANTS[4])[1]), 9)

    def test_all_estimators_construct(self):
        for name in VARIANTS:
            self.assertIsNotNone(estimator(name))

    def test_unknown_variant_rejected(self):
        with self.assertRaises(ValueError):
            feature_columns("unknown")


if __name__ == "__main__":
    unittest.main()
