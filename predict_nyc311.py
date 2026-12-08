"""Local DEVELOPMENT inference for the NYC 311 completed-case model.

Only load joblib files you created yourself or otherwise fully trust.
This is not a production-facing inference contract for all incoming requests.
"""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

EXPECTED_FIELDS = ('complaint_type', 'borough', 'channel', 'hour', 'weekday', 'month')


def load_verified_model(model_dir):
    model_dir = Path(model_dir)
    metadata = json.loads((model_dir / 'metadata.json').read_text(encoding='utf-8'))
    if metadata.get('status') != 'NYC311_DEVELOPMENT_MODEL_SAVED':
        raise ValueError('Expected a development model metadata file')
    if tuple(metadata.get('feature_order', ())) != EXPECTED_FIELDS:
        raise ValueError('Unexpected feature order')
    threshold = metadata.get('threshold')
    if not isinstance(threshold, (float, int)) or not 0 < threshold < 1:
        raise ValueError('Invalid threshold')
    model_file = model_dir / 'model.joblib'
    digest = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if digest != metadata.get('model_sha256'):
        raise ValueError('Model checksum mismatch; refusing unsafe deserialization')
    # Hash verification detects accidental changes, not maliciously authored joblib files.
    model = joblib.load(model_file)
    if not hasattr(model, 'predict_proba'):
        raise ValueError('Expected classifier with predict_proba')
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
        model, metadata = load_verified_model(args.model_dir)
        print(json.dumps(predict(model, metadata, request), indent=2))
    except (ValueError, OSError, KeyError, TypeError, IndexError, AttributeError, json.JSONDecodeError) as exc:
        p.exit(1, f'Inference refused: {exc}\nIf this is a scikit-learn compatibility error, use the same version that saved the model (1.7.2).\n')


if __name__ == '__main__':
    main()
