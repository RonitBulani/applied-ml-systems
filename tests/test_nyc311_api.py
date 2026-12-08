"""API contract tests. No model joblib or external API access required."""
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import nyc311_api


class FakeClassifier:
    def predict_proba(self, values):
        assert values.shape == (1, 6)
        return np.array([[0.3, 0.7]])


META = {"threshold": 0.4, "model_sha256": "local-test-digest"}
SAMPLE = {"created_date": "2025-09-03T14:00:00", "complaint_type": "Street Condition",
          "borough": "BROOKLYN", "channel": "ONLINE"}


class ApiTests(unittest.TestCase):
    def setUp(self):
        nyc311_api.get_model.cache_clear()
        self.patcher = patch.object(nyc311_api, "get_model", return_value=(FakeClassifier(), META))
        self.patcher.start()
        self.client = TestClient(nyc311_api.app)

    def tearDown(self):
        self.patcher.stop()
        nyc311_api.get_model.cache_clear()

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["status"], "ok")

    def test_ready(self):
        r = self.client.get("/ready")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["threshold"], 0.4)

    def test_predict(self):
        r = self.client.post("/predict", json=SAMPLE)
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["probability_over_72h"], 0.7)
        self.assertTrue(r.json()["predicted_over_72h"])
        self.assertEqual(r.json()["features_used"]["weekday"], "2")

    def test_bad_timestamp_rejected(self):
        r = self.client.post("/predict", json={**SAMPLE, "created_date": "not-a-date"})
        self.assertEqual(r.status_code, 422)

    def test_extra_field_rejected(self):
        r = self.client.post("/predict", json={**SAMPLE, "closed_date": "2025-09-04"})
        self.assertEqual(r.status_code, 422)

    def test_missing_date_rejected(self):
        r = self.client.post("/predict", json={"borough": "BROOKLYN"})
        self.assertEqual(r.status_code, 422)

    def test_model_unavailable(self):
        with patch.object(nyc311_api, "get_model", side_effect=FileNotFoundError("private file")):
            r = self.client.post("/predict", json=SAMPLE)
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("private file", r.text)


if __name__ == "__main__":
    unittest.main()
