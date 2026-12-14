"""Regression checks for the NYC completed-case development API."""
import csv
import hashlib
import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import nyc311_api as api
import predict_nyc311 as inference
import save_nyc311_model as saver
from train_nyc311_multiseason import execute


class ServingTests(unittest.TestCase):
    def test_explicit_local_times(self):
        for stamp in ('2026-03-08T01:59:59.999999', '2026-03-08T03:00',
                      '2026-11-01 00:59', '2026-11-01T02:00:00',
                      '2024-02-29T00:00:00.000'):
            with self.subTest(stamp=stamp):
                _, fields = inference.prepare_request({'created_date': stamp})
                self.assertEqual(fields['hour'], str(int(stamp[11:13])))

    def test_gap_and_repeat(self):
        for stamp in ('2026-03-08T02:00', '2026-03-08 02:59:59',
                      '2026-11-01T01:00', '2026-11-01T01:59:59.999'):
            with self.subTest(stamp=stamp), self.assertRaisesRegex(ValueError, 'Ambiguous'):
                inference.prepare_request({'created_date': stamp})

    def test_incomplete_or_malformed(self):
        for stamp in ('2026-12-14', '20261214', '2026-01-01T17', '2026-02-29T12:00',
                      '2026-12-14X13:12', '2026-12-14T01:20:30.1234567', '2026-12-14T12:00Z'):
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                inference.prepare_request({'created_date': stamp})

    def test_incompatible_selection_leaves_no_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / 'report.json'
            report.write_text(json.dumps({
                'status': 'NYC311_MULTISEASON_DEVELOPMENT_VALIDATION',
                'selection_metric': '2025 pooled March+September average precision',
                'selected_model': 'complaint_type_only',
                'selected_threshold': 0.4,
            }))
            with patch.object(saver, 'read_data') as read, self.assertRaisesRegex(ValueError, 'six-field'):
                saver.build(root, report, root / 'model')
            read.assert_not_called()
            self.assertFalse((root / 'model').exists())

    def test_fitted_model_checks(self):
        for count, classes in [(1, [0, 1]), (6, [1, 0]), (6, [0, 1, 2])]:
            with self.subTest(count=count, classes=classes), self.assertRaises(ValueError):
                inference.check_classifier(SimpleNamespace(
                    predict_proba=lambda x: None, n_features_in_=count, classes_=classes))

    def test_unrounded_decision(self):
        for probability in (0.3999999, 0.4, 0.4000001):
            model = SimpleNamespace(predict_proba=lambda x: np.array([[1-probability, probability]]))
            result = inference.predict(model, {'threshold': 0.4, 'model_sha256': 'test'},
                                       {'created_date': '2026-12-14T12:00'})
            self.assertEqual(result['predicted_over_72h'], probability >= 0.4)

    def test_saved_synthetic_model_through_api(self):
        # Use a private fixture only. Never load a model from the developer's local_data.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'closed_requests.csv'
            with data.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['created_date', *inference.EXPECTED_FIELDS, 'over_72h'])
                for year, month in [(2024, 3), (2024, 9), (2025, 3), (2025, 9), (2026, 9)]:
                    for i in range(120):
                        dt = datetime(year, month, 1 + i // 24, i % 24)
                        writer.writerow([dt.isoformat(), 'Noise', 'BROOKLYN',
                                         'PHONE' if i % 2 else 'ONLINE', dt.hour,
                                         dt.weekday(), month, i % 2])
            (root / 'summary.json').write_text(json.dumps({
                'csv_sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
                'model_rows': 600, 'positive_rows': 300,
            }))
            report = root / 'report.json'
            report.write_text(json.dumps(execute(root)))
            folder = root / 'model'
            meta = saver.build(root, report, folder)
            request = {'created_date': '2025-09-02T16:30', 'channel': 'PHONE'}
            expected = inference.predict(*inference.load_verified_model(folder), request)
            api.get_model.cache_clear()
            self.addCleanup(api.get_model.cache_clear)
            pin = hashlib.sha256((folder / 'metadata.json').read_bytes()).hexdigest()
            with patch.dict(os.environ, NYC311_MODEL_DIR=str(folder),
                            NYC311_METADATA_SHA256=pin), TestClient(api.app) as client:
                self.assertEqual(client.get('/ready').json()['model_sha256'], meta['model_sha256'])
                self.assertEqual(client.post('/predict', json=request).json(), expected)
                for stamp in ('2026-12-14', '2026-03-08T02:30', '2026-11-01T01:30'):
                    response = client.post('/predict', json={'created_date': stamp})
                    self.assertEqual(response.status_code, 422)
                meta['model_name'] = 'complaint_type_only'
                (folder / 'metadata.json').write_text(json.dumps(meta))
                api.get_model.cache_clear()
                os.environ['NYC311_METADATA_SHA256'] = hashlib.sha256(
                    (folder / 'metadata.json').read_bytes()).hexdigest()
                with patch.object(inference.joblib, 'load') as loader:
                    self.assertEqual(client.get('/ready').status_code, 503)
                    loader.assert_not_called()
