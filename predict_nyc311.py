"""Local DEVELOPMENT inference for the NYC 311 completed-case model.

Only load joblib files you created yourself or otherwise fully trust.
This is not a production-facing inference contract for all incoming requests.
"""
import argparse
import hashlib
import json
import io
import os
import re
from zoneinfo import ZoneInfo
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

NYC = ZoneInfo('America/New_York')
LOCAL_TIME = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:[.][0-9]{1,6})?)?')
SERVING_MODEL = 'request_time_features'
EXPECTED_FIELDS = ('complaint_type', 'borough', 'channel', 'hour', 'weekday', 'month')


def check_classifier(model):
    if not callable(getattr(model, 'predict_proba', None)):
        raise ValueError('Expected classifier with predict_proba')
    if getattr(model, 'n_features_in_', None) != len(EXPECTED_FIELDS):
        raise ValueError('Unexpected fitted feature count')
    if not np.array_equal(getattr(model, 'classes_', None), [0, 1]):
        raise ValueError('Expected binary classes in order [0, 1]')


def release_pin():
    pin = os.environ.get('NYC311_METADATA_SHA256', '').strip().lower()
    if not re.fullmatch('[0-9a-f]{64}', pin):
        raise ValueError('Set NYC311_METADATA_SHA256 from a trusted release receipt')
    return pin


def load_verified_model(model_dir, *, trusted_metadata_sha256=None):
    # The unpinned path is for local packaging tests of a just-created artifact.
    # API and CLI callers must supply an independent pin via release_pin().
    model_dir = Path(model_dir)
    raw = (model_dir / 'metadata.json').read_bytes()
    if trusted_metadata_sha256 is not None and hashlib.sha256(raw).hexdigest() != trusted_metadata_sha256:
        raise ValueError('Metadata does not match the approved release')
    metadata = json.loads(raw)
    if not isinstance(metadata, dict):
        raise ValueError('Invalid model metadata')
    if metadata.get('status') != 'NYC311_DEVELOPMENT_MODEL_SAVED':
        raise ValueError('Expected a development model metadata file')
    if tuple(metadata.get('feature_order', ())) != EXPECTED_FIELDS:
        raise ValueError('Unexpected feature order')
    if metadata.get('model_name', SERVING_MODEL) != SERVING_MODEL:
        raise ValueError('Unsupported model name')
    threshold = metadata.get('threshold')
    if not isinstance(threshold, (float, int)) or not 0 < threshold < 1:
        raise ValueError('Invalid threshold')
    model_file = model_dir / 'model.joblib'
    payload = model_file.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != metadata.get('model_sha256'):
        raise ValueError('Model checksum mismatch; refusing unsafe deserialization')
    # Hash verification detects accidental changes, not maliciously authored joblib files.
    # Use precisely the bytes just checked, even if the path changes.
    model = joblib.load(io.BytesIO(payload))
    check_classifier(model)
    return model, metadata


def prepare_request(request):
    if not isinstance(request, dict):
        raise ValueError('Input must be a JSON object')
    if 'created_date' not in request:
        raise ValueError('created_date required; feature values derived from creation timestamp')
    raw_date = request['created_date']
    if not isinstance(raw_date, str):
        raise ValueError('created_date must be a timestamp string')
    try:
        created = datetime.fromisoformat(raw_date)
    except ValueError as exc:
        raise ValueError('Invalid ISO-format created_date') from exc
    if created.tzinfo is not None:
        raise ValueError('Timezone-aware timestamp not supported; use NYC local naive timestamp')
    if not LOCAL_TIME.fullmatch(raw_date):
        raise ValueError('Expected YYYY-MM-DDTHH:MM with optional seconds and fractional seconds')
    # The API receives no offset or fold indicator. Both a spring gap and
    # a repeated autumn hour have different possible offsets under PEP 495.
    if created.replace(tzinfo=NYC, fold=0).utcoffset() != created.replace(tzinfo=NYC, fold=1).utcoffset():
        raise ValueError('Ambiguous or nonexistent New York local time')
    categories = {}
    for key in ('complaint_type', 'borough', 'channel'):
        value = request.get(key)
        if value is None or value == '':
            value = 'UNKNOWN'
        if not isinstance(value, str) or len(value) > 200:
            raise ValueError(f'{key} must be a string no longer than 200 characters')
        categories[key] = value
    # Explicitly derive calendar fields to prevent inconsistent or manipulated inputs.
    row = {**categories, 'hour': str(created.hour),
           'weekday': str(created.weekday()), 'month': str(created.month)}
    return np.array([[row[field] for field in EXPECTED_FIELDS]], dtype=object), row


def predict(model, metadata, request):
    x, features = prepare_request(request)
    probability = float(model.predict_proba(x)[0, 1])
    if not np.isfinite(probability) or probability < 0 or probability > 1:
        raise ValueError('Model produced invalid probability')
    threshold = float(metadata['threshold'])
    return {'status': 'NYC311_DEVELOPMENT_PREDICTION',
            'probability_over_72h': round(probability, 6),
            'predicted_over_72h': bool(probability >= threshold),
            'threshold': threshold, 'features_used': features,
            'model_sha256': metadata['model_sha256'],
            'warning': ('Prediction is conditional on the historical completed-case training cohort; '
                        'do not interpret it as validated risk for all new requests.')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True, help='JSON object with complaint_type, borough, channel, created_date')
    args = p.parse_args()
    try:
        request = json.loads(args.input.read_text(encoding='utf-8'))
        model, metadata = load_verified_model(args.model_dir, trusted_metadata_sha256=release_pin())
        print(json.dumps(predict(model, metadata, request), indent=2))
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError) as exc:
        p.exit(1, f'Inference refused: {exc}\nIf this is a scikit-learn compatibility error, use the same version that saved the model (1.7.2).\n')


if __name__ == '__main__':
    main()
