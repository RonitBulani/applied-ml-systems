import unittest

import numpy as np

from compare_olist_nonlinear import MODEL_NAMES, build_model, nonlinear_model


class OlistNonlinearComparisonTests(unittest.TestCase):
    def test_expected_models(self):
        self.assertEqual(len(MODEL_NAMES), 4)
        self.assertIn("cart_hist_gradient_boosting", MODEL_NAMES)

    def test_unknown_model_rejected(self):
        with self.assertRaises(ValueError):
            build_model("future_delivery_timestamp")

    def test_nonlinear_pipeline_predicts_probabilities(self):
        x = np.asarray([
            ["SP" if i % 2 else "RJ", str(1 + i % 4), str(i % 7),
             str(i % 24), float(i % 3), float(i % 9),
             float(i % 5), float(i % 2)]
            for i in range(160)
        ], dtype=object)
        y = np.asarray([i % 7 == 0 for i in range(len(x))], dtype=int)
        model = nonlinear_model()
        model.fit(x[:120], y[:120])
        p = model.predict_proba(x[120:])[:, 1]
        self.assertEqual(p.shape, (40,))
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())


if __name__ == "__main__":
    unittest.main()
