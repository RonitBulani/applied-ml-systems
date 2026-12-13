import math
import unittest
from olist_v3_features import assemble_order, choose_category, nonnegative_or_missing, product_metrics
from compare_olist_v3 import model


class OlistV3FeatureTests(unittest.TestCase):
    def setUp(self):
        self.products = {
            "p1": {"product_category_name":"home", "product_weight_g":"100", "product_length_cm":"2", "product_height_cm":"3", "product_width_cm":"4"},
            "p2": {"product_category_name":"", "product_weight_g":"", "product_length_cm":"", "product_height_cm":"3", "product_width_cm":"4"},
        }
        self.sellers = {"s1":{"seller_state":"SP"}, "s2":{"seller_state":"RJ"}}

    def test_same_state(self):
        x = assemble_order([{"product_id":"p1","seller_id":"s1"}],self.products,self.sellers,"SP")
        self.assertEqual(x[:2],("SAME_STATE","home"))
        self.assertAlmostEqual(x[2],math.log1p(100))
        self.assertAlmostEqual(x[3],math.log1p(24))
        self.assertEqual(x[4],0)

    def test_different_state(self):
        x=assemble_order([{"product_id":"p1","seller_id":"s1"}],self.products,self.sellers,"RJ")
        self.assertEqual(x[0],"DIFFERENT_STATE")

    def test_multi_seller_states_and_missing(self):
        x=assemble_order([{"product_id":"p1","seller_id":"s1"}, {"product_id":"p2","seller_id":"s2"}],self.products,self.sellers,"SP")
        self.assertEqual(x[0],"MULTIPLE_SELLER_STATES")
        self.assertEqual(x[1],"UNKNOWN")  # lexicographic tie
        self.assertEqual(x[4],0.5)

    def test_duplicate_product_items_counted(self):
        x=assemble_order([{"product_id":"p1","seller_id":"s1"}]*2,self.products,self.sellers,"SP")
        self.assertAlmostEqual(x[2],math.log1p(200))

    def test_unknown_product_rejected(self):
        with self.assertRaises(ValueError):
            assemble_order([{"product_id":"not-present","seller_id":"s1"}],self.products,self.sellers,"SP")

    def test_unknown_seller_rejected(self):
        with self.assertRaises(ValueError):
            assemble_order([{"product_id":"p1","seller_id":"unknown"}],self.products,self.sellers,"SP")

    def test_empty_order_rejected(self):
        with self.assertRaises(ValueError):
            assemble_order([],self.products,self.sellers,"SP")

    def test_bad_numeric_rejected(self):
        for value in ("-1", "NaN", "inf", "cat"):
            with self.assertRaises(ValueError):
                nonnegative_or_missing(value)

    def test_missing_numeric(self):
        self.assertIsNone(nonnegative_or_missing(""))
        self.assertEqual(product_metrics(self.products["p2"]),(None,None))

    def test_tie_determinism(self):
        self.assertEqual(choose_category({"z":2,"a":2}),"a")

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            model("not-a-model")

    def test_model_schemas_construct(self):
        for name in ("existing_cart_promise_logistic","expanded_logistic","expanded_hist_gradient_boosting"):
            self.assertIsNotNone(model(name))


if __name__ == "__main__":
    unittest.main()
