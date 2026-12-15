import unittest
from unittest.mock import Mock

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from ml_common.classification import fit_binary, fit_predict_binary, positive_probabilities


class SharedClassificationTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([["a", "m"], ["b", "m"], ["a", "n"], ["b", "n"]], dtype=object)
        self.y = np.array([0, 1, 0, 1])

    def test_original_categorical_estimator_parity(self):
        def model():
            return make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression())
        validation = np.array([["unseen", "m"], ["b", "n"]], dtype=object)
        expected = model().fit(self.x, self.y).predict_proba(validation)[:, 1]
        np.testing.assert_array_equal(fit_predict_binary(model(), self.x, self.y, validation),
                                      expected)

    def test_dummy_prior_parity(self):
        estimator = DummyClassifier(strategy="prior")
        np.testing.assert_array_equal(fit_predict_binary(estimator, self.x, self.y, self.x),
                                      np.full(4, .5))

    def test_invalid_dimensions_before_fit(self):
        for x, v in [(self.x[:, :1], self.x), (self.x[:0], self.x),
                     (self.x, self.x[:0]), (self.x[:, 0], self.x)]:
            estimator = Mock()
            with self.assertRaises(ValueError):
                fit_predict_binary(estimator, x, self.y, v)
            estimator.fit.assert_not_called()

    def test_invalid_labels_before_fit(self):
        for labels in [[0, 0, 0, 0], [0, 1, 2, 0], [0, 1, float("nan"), 1],
                       [0, 1], [[0], [1], [0], [1]], ["0", "1", "0", "1"]]:
            estimator = Mock()
            with self.assertRaisesRegex(ValueError, "binary training labels"):
                fit_binary(estimator, self.x, labels)
            estimator.fit.assert_not_called()

    def test_invalid_class_order_before_prediction(self):
        for classes in [[1, 0], [0, 1, 2], [0], None]:
            estimator = Mock(classes_=classes)
            with self.assertRaisesRegex(ValueError, "ordered binary classes"):
                positive_probabilities(estimator, self.x, feature_count=2)
            estimator.predict_proba.assert_not_called()

    def test_invalid_predictions(self):
        for values in [np.ones((4, 3)), np.ones((3, 2)), np.ones(4),
                       np.tile([float("nan"), 1.], (4, 1)),
                       np.tile([-.1, 1.1], (4, 1)), np.tile([.4, .4], (4, 1))]:
            estimator = Mock(classes_=[0, 1])
            estimator.predict_proba.return_value = values
            with self.assertRaisesRegex(ValueError, "Invalid binary probability"):
                positive_probabilities(estimator, self.x, feature_count=2)

    def test_probability_not_rounded_or_clipped(self):
        estimator = Mock(classes_=[0, 1])
        p = np.array([.3999999, .4000001, 0., 1.])
        estimator.predict_proba.return_value = np.c_[1-p, p]
        np.testing.assert_array_equal(positive_probabilities(estimator, self.x, feature_count=2), p)


class NYCTrainingParityTests(unittest.TestCase):
    def test_multiseason_report_matches_direct_execution(self):
        import csv
        import hashlib
        import json
        import tempfile
        from datetime import datetime, timedelta
        from pathlib import Path
        from unittest.mock import patch

        from train_nyc311_multiseason import execute

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "closed_requests.csv"
            with path.open("w", newline="", encoding="utf-8") as output:
                writer = csv.writer(output)
                writer.writerow(["created_date", "complaint_type", "borough", "channel",
                                 "hour", "weekday", "month", "over_72h"])
                for year, month in [(2024, 3), (2024, 9), (2025, 3), (2025, 9), (2026, 9)]:
                    for i in range(120):
                        stamp = datetime(year, month, 1) + timedelta(hours=i)
                        writer.writerow([stamp.isoformat(), f"category{i % 3}", "B",
                                         f"channel{i % 2}", stamp.hour, stamp.weekday(),
                                         month, i % 2])
            (root / "summary.json").write_text(json.dumps({
                "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "model_rows": 600, "positive_rows": 300,
            }))
            with patch("train_nyc311_baseline.fit_binary", side_effect=lambda m, x, y: m.fit(x, y)), patch(
                    "train_nyc311_multiseason.positive_probabilities",
                    side_effect=lambda m, x, feature_count: m.predict_proba(x)[:, 1]):
                direct = execute(root)
            self.assertEqual(execute(root), direct)
