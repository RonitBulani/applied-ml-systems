import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from predict_nyc311 import load_verified_model, prepare_request, predict


class FakeClassifier:
    def predict_proba(self, x):
        assert x.shape == (1, 6)
        return np.array([[0.3, 0.7]])


class InferenceTests(unittest.TestCase):
    def test_date_fields_derived(self):
        _, row = prepare_request({'complaint_type': 'Street Condition', 'borough': 'BROOKLYN',
                                  'channel': 'ONLINE', 'created_date': '2025-09-03T14:30:00'})
        self.assertEqual((row['hour'], row['weekday'], row['month']), ('14', '2', '9'))

    def test_timezone_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Timezone-aware'):
            prepare_request({'created_date': '2025-09-03T14:30:00+00:00'})

    def test_prediction_threshold(self):
        result = predict(FakeClassifier(), {'threshold': 0.4, 'model_sha256': 'demo'},
                         {'created_date': '2025-09-03T14:30:00'})
        self.assertTrue(result['predicted_over_72h'])
        self.assertEqual(result['probability_over_72h'], 0.7)

    def test_checksum_guard_before_deserialization(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / 'model.joblib').write_bytes(b'invalid artifact')
            (p / 'metadata.json').write_text(json.dumps({
                'status': 'NYC311_DEVELOPMENT_MODEL_SAVED',
                'feature_order': ['complaint_type','borough','channel','hour','weekday','month'],
                'threshold': 0.4, 'model_sha256': 'wrong'}))
            with patch('predict_nyc311.joblib.load') as load:
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    load_verified_model(p)
                load.assert_not_called()


if __name__ == '__main__':
    unittest.main()
