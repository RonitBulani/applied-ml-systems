"""Read-only inspection of Ronit's original local NYC development release. No model loading."""
import hashlib
import json
from pathlib import Path
import sys

MODEL = 'ecf88c26a442a1f288201dd6a993744da0077dd44bbbee11b480a32ed2871630'
DATA = '09974a5a7897c234a1ed764a8580453f52c9d08a7a5a78a488839e23ae28cba6'
FIELDS = ['complaint_type','borough','channel','hour','weekday','month']

def check(meta, model_hash):
    expected = dict(status='NYC311_DEVELOPMENT_MODEL_SAVED',model_name='request_time_features',
                    feature_order=FIELDS,threshold=0.4,dataset_sha256=DATA,model_sha256=MODEL,
                    train_rows_2024=125662,validation_rows_2025=129783,excluded_2026_rows=68532)
    if not isinstance(meta,dict):
        return ['metadata format']
    failures=[k for k,v in expected.items() if meta.get(k)!=v]
    if model_hash!=MODEL:
        failures.append('saved model bytes')
    return failures

def main():
    root=Path(sys.argv[1]) if len(sys.argv)>1 else Path('local_data/nyc311_dev_model_v1')
    raw=(root/'metadata.json').read_bytes()
    with (root/'model.joblib').open('rb') as f:
        model_hash=hashlib.file_digest(f,'sha256').hexdigest()
    failures=check(json.loads(raw),model_hash)
    if failures:
        raise SystemExit('REVIEW REQUIRED. Differences in '+', '.join(failures)+'. Preserve both files.')
    print('NYC_RELEASE_FIELDS_MATCH')
    print('Model SHA-256',model_hash)
    print('Candidate metadata SHA-256',hashlib.sha256(raw).hexdigest())
    print('No model loaded. Keep the reviewed metadata digest outside the model directory.')
if __name__=='__main__':
    try:
        main()
    except (OSError,ValueError) as e:
        raise SystemExit('Cannot inspect model. Check the folder and metadata. '+type(e).__name__)
