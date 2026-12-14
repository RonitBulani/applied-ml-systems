import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import nyc311_api as api
import predict_nyc311 as inference


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.file = self.folder / 'metadata.json'
        self.payload = self.folder / 'model.joblib'
        self.payload.write_bytes(b'placeholder')
        self.meta = dict(status='NYC311_DEVELOPMENT_MODEL_SAVED', threshold=0.4,
                         feature_order=inference.EXPECTED_FIELDS,
                         model_sha256=hashlib.sha256(self.payload.read_bytes()).hexdigest())
        self.file.write_text(json.dumps(self.meta))
        self.pin = hashlib.sha256(self.file.read_bytes()).hexdigest()
        api.get_model.cache_clear()
        self.addCleanup(api.get_model.cache_clear)

    def blocked(self, pin):
        with patch.dict(os.environ, NYC311_MODEL_DIR=str(self.folder), NYC311_METADATA_SHA256=pin), \
                patch.object(inference.joblib, 'load') as load, TestClient(api.app) as client:
            self.assertEqual(client.get('/health').status_code, 200)
            self.assertEqual(client.get('/ready').status_code, 503)
            response = client.post('/predict', json={'created_date': '2025-01-01T12:00'})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn(str(self.folder), response.text)
            load.assert_not_called()

    def test_pin_missing_or_malformed(self):
        for pin in ('', 'short', 'z' * 64):
            with self.subTest(pin=pin):
                self.blocked(pin)

    def test_metadata_changed(self):
        self.file.write_text(json.dumps(dict(self.meta, threshold=0.1)))
        self.blocked(self.pin)

    def test_both_files_replaced(self):
        self.payload.write_bytes(b'replacement')
        changed = dict(self.meta, model_sha256=hashlib.sha256(self.payload.read_bytes()).hexdigest())
        self.file.write_text(json.dumps(changed))
        self.blocked(self.pin)

    def test_payload_changed(self):
        self.payload.write_bytes(b'changed')
        self.blocked(self.pin)

    def test_checked_bytes_reused(self):
        def inspect(stream):
            self.payload.write_bytes(b'changed')
            self.assertEqual(stream.read(), b'placeholder')
            raise ValueError('inspection complete')

        with patch.object(inference.joblib, 'load', side_effect=inspect):
            with self.assertRaisesRegex(ValueError, 'inspection complete'):
                inference.load_verified_model(self.folder, trusted_metadata_sha256=self.pin)
