import unittest
from datetime import datetime

import numpy as np

from compare_olist_promise_features import (
    PROMISE_INDEX, VARIANTS, make_model, promise_days,
)


class OlistPromiseComparisonTests(unittest.TestCase):
    def test_promise_uses_calendar_days(self):
        self.assertEqual(
            promise_days(datetime(2018, 1, 1, 23), datetime(2018, 1, 2, 0)),
            1,
        )

    def test_negative_promise_is_rejected(self):
        with self.assertRaises(ValueError):
            promise_days(datetime(2018, 1, 10), datetime(2018, 1, 9))

    def test_variants_use_promise_only_when_declared(self):
        self.assertNotIn(PROMISE_INDEX, VARIANTS["purchase_time_location"])
        self.assertIn(PROMISE_INDEX, VARIANTS["purchase_time_plus_promise_provisional"])
        self.assertIn(PROMISE_INDEX, VARIANTS["purchase_time_cart_promise_provisional"])
        self.assertNotIn(PROMISE_INDEX, VARIANTS["purchase_time_plus_cart_provisional"])

    def test_models_fit_with_expected_input_columns(self):
        x = np.asarray([
            ["SP" if i % 2 else "RJ", str(1 + i % 12),
             str(i % 7), str(i % 24), float(i % 4),
             float(i % 9), float(i % 8), float(i % 3),
             float(10 + i % 20)]
            for i in range(80)
        ], dtype=object)
        y = np.asarray([i % 7 == 0 for i in range(80)], dtype=int)
        for name in VARIANTS:
            with self.subTest(name=name):
                estimator = make_model(name)
                estimator.fit(x[:60], y[:60])
                p = estimator.predict_proba(x[60:])[:, 1]
                self.assertEqual(len(p), 20)
                self.assertTrue(np.isfinite(p).all())


if __name__ == "__main__":
    unittest.main()
