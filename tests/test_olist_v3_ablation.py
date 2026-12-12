import unittest
from ablate_olist_v3 import BASE_CATEGORICAL, BASE_NUMERIC, PRODUCT_NUMERIC, VARIANTS, included_columns, build_model, run

class OlistV3AblationTests(unittest.TestCase):
    def test_exact_variants(self):
        self.assertEqual(len(VARIANTS), 4)

    def test_baseline_columns(self):
        self.assertEqual(included_columns(VARIANTS[0]), (BASE_CATEGORICAL, BASE_NUMERIC))

    def test_seller_only(self):
        cats, nums = included_columns("plus_seller_relation")
        self.assertEqual(cats, BASE_CATEGORICAL + (9,))
        self.assertEqual(nums, BASE_NUMERIC)

    def test_product_only(self):
        cats, nums = included_columns("plus_product_features")
        self.assertEqual(cats, BASE_CATEGORICAL + (10,))
        self.assertEqual(nums, BASE_NUMERIC + PRODUCT_NUMERIC)

    def test_combined(self):
        cats, nums = included_columns("plus_seller_and_product")
        self.assertEqual(cats, BASE_CATEGORICAL + (9,10))
        self.assertEqual(nums, BASE_NUMERIC + PRODUCT_NUMERIC)

    def test_nonoverlapping_columns(self):
        for v in VARIANTS:
            cats, nums = included_columns(v)
            self.assertFalse(set(cats) & set(nums))
            self.assertTrue(all(0 <= i < 14 for i in cats + nums))

    def test_unknown_variant(self):
        with self.assertRaises(ValueError):
            included_columns("unknown")

    def test_build_models(self):
        for variant in VARIANTS:
            self.assertIsNotNone(build_model(variant))

    def test_reject_changed_folds_without_loading(self):
        with self.assertRaises(ValueError):
            run("unused", months=("2018-06",))
        with self.assertRaises(ValueError):
            run("unused", gap_days=0)

if __name__ == "__main__":
    unittest.main()
