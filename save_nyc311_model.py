"""Persist the selected NYC311 development model without using 2026 outcomes.

Requires the existing train_nyc311_baseline.py, numpy, scikit-learn and joblib.
A saved model is a DEVELOPMENT artefact, not production approval.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from train_nyc311_baseline import FEATURES, fit_model, metrics, prep, read_data
from train_nyc311_multiseason import check_dates
from predict_nyc311 import EXPECTED_FIELDS, SERVING_MODEL, check_classifier, load_verified_model


def build(dataset_dir: Path, validation_path: Path, output_dir: Path):
    if output_dir.exists():
        raise ValueError('Output folder exists; choose a new folder')
    validation = json.loads(validation_path.read_text(encoding='utf-8'))
    if validation.get('status') != 'NYC311_MULTISEASON_DEVELOPMENT_VALIDATION':
        raise ValueError('Unexpected validation report')
    if validation.get('selection_metric') != '2025 pooled March+September average precision':
        raise ValueError('Unexpected model selection policy')
    selected = validation.get('selected_model')
    if selected != SERVING_MODEL or tuple(FEATURES) != EXPECTED_FIELDS:
        raise ValueError('Only the six-field request_time_features model can be packaged for this API')
    threshold = float(validation.get('selected_threshold'))
    if not 0 < threshold < 1:
        raise ValueError('Invalid decision threshold')

    rows, labels, years, fingerprint = read_data(dataset_dir)
    period_counts = check_dates(dataset_dir)
    if fingerprint != validation.get('csv_sha256'):
        raise ValueError('Validation report does not match input dataset SHA-256')
    train_ix = np.flatnonzero(years == 2024)
    valid_ix = np.flatnonzero(years == 2025)
    if len(train_ix) != validation['train']['rows'] or int(labels[train_ix].sum()) != validation['train']['positive']:
        raise ValueError('Training cohort differs from validation report')
    if len(valid_ix) != validation['validation']['rows'] or int(labels[valid_ix].sum()) != validation['validation']['positive']:
        raise ValueError('Validation cohort differs from validation report')
    if int(np.sum(years == 2026)) != validation['untouched_2026_rows']:
        raise ValueError('2026 integrity count differs')

    fields = EXPECTED_FIELDS
    model = fit_model(selected, prep([rows[i] for i in train_ix], fields), labels[train_ix], fields)
    check_classifier(model)
    probabilities = model.predict_proba(prep([rows[i] for i in valid_ix], fields))[:, 1]
    reproduced = metrics(labels[valid_ix], probabilities, threshold)
    expected = validation['models'][selected]
    for key in ('average_precision_pr_auc', 'roc_auc', 'brier_score', 'f1', 'precision', 'recall', 'tp', 'fp', 'tn', 'fn'):
        if isinstance(expected[key], float):
            if abs(reproduced[key] - expected[key]) > 0.000002:
                raise ValueError(f'Validation reproduction mismatch in {key}: {reproduced[key]} vs {expected[key]}')
        elif reproduced[key] != expected[key]:
            raise ValueError(f'Validation reproduction mismatch in {key}')

    # Never fit, score, or tune using the 2026 observations.
    output_dir.mkdir(parents=True)
    model_file = output_dir / 'model.joblib'
    joblib.dump(model, model_file)
    model_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
    meta = {
        'status': 'NYC311_DEVELOPMENT_MODEL_SAVED',
        'model_name': selected,
        'feature_order': list(fields),
        'threshold': threshold,
        'dataset_sha256': fingerprint,
        'model_sha256': model_sha,
        'train_rows_2024': len(train_ix),
        'validation_rows_2025': len(valid_ix),
        'excluded_2026_rows': int(np.sum(years == 2026)),
        'period_rows': period_counts,
        'reproduced_validation_metrics': reproduced,
        'warning': 'Development completed-case model. Creation-time feature provenance and open-case selection bias unresolved. Never load untrusted joblib files.',
    }
    (output_dir / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    reloaded, _ = load_verified_model(output_dir)
    probe = prep([rows[i] for i in valid_ix[:20]], fields)
    if not np.allclose(reloaded.predict_proba(probe), model.predict_proba(probe)):
        raise ValueError('Saved model fails reload smoke test')
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-dir', type=Path, required=True)
    p.add_argument('--validation-report', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    try:
        print(json.dumps(build(a.dataset_dir, a.validation_report, a.output_dir), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as e:
        p.exit(1, f'Model packaging refused: {e}\n')


if __name__ == '__main__':
    main()
