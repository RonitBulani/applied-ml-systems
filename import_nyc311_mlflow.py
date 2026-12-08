"""Register previously completed NYC311 development results in local MLflow.

This is a retrospective import, not a new training or validation run.
No dataset rows are uploaded or logged. Never deserialize the joblib file here.
"""
import argparse
import hashlib
import json
from pathlib import Path

METRIC_FIELDS = {
    'average_precision_pr_auc', 'roc_auc', 'brier_score', 'precision',
    'recall', 'f1', 'tp', 'fp', 'tn', 'fn', 'n', 'positive', 'positive_rate',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(report_file, model_dir):
    report = json.loads(report_file.read_text(encoding='utf-8'))
    metadata = json.loads((model_dir / 'metadata.json').read_text(encoding='utf-8'))
    model_path = model_dir / 'model.joblib'
    if report.get('status') != 'NYC311_MULTISEASON_DEVELOPMENT_VALIDATION':
        raise ValueError('Not a multiseason development validation report')
    if metadata.get('status') != 'NYC311_DEVELOPMENT_MODEL_SAVED':
        raise ValueError('Not a saved NYC311 development model')
    if report['csv_sha256'] != metadata['dataset_sha256']:
        raise ValueError('Dataset hash mismatch between report and saved model')
    if sha(model_path) != metadata['model_sha256']:
        raise ValueError('Model artifact SHA-256 mismatch')
    selected = report['selected_model']
    if selected != metadata['model_name']:
        raise ValueError('Selected model mismatch')
    if abs(float(report['selected_threshold'])-float(metadata['threshold']))>1e-9:
        raise ValueError('Selected threshold mismatch')
    expected = report['models'][selected]
    actual = metadata['reproduced_validation_metrics']
    for field in METRIC_FIELDS | {'threshold'}:
        if field in expected and (field not in actual or abs(float(expected[field])-float(actual[field]))>1e-6):
            raise ValueError('Saved model validation metric mismatch: ' + field)
    return report, metadata, model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validation-report', type=Path, required=True)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--tracking-db', type=Path, default=Path('local_data/mlflow.db'))
    parser.add_argument('--receipt', type=Path, default=Path('local_data/nyc311_mlflow_import_receipt.json'))
    parser.add_argument('--experiment', default='nyc311-completed-case-development')
    args = parser.parse_args()
    if args.receipt.exists():
        parser.error(f'Receipt exists: {args.receipt}. Refusing to create duplicate runs.')
    report, metadata, model_path = prepare(args.validation_report, args.model_dir)
    import mlflow
    args.tracking_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = 'sqlite:///' + args.tracking_db.as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    run_ids = {}
    for name, scores in report['models'].items():
        with mlflow.start_run(run_name=f'2024-train_2025-validation_{name}', tags={
            'origin': 'retrospective_import',
            'scope': 'completed_case_development_only',
            'train_period': '2024-03-and-09',
            'validation_period': '2025-03-and-09',
            'test_period_evaluated': 'none',
            'model_name': name,
            'selected_model': str(name == report['selected_model']).lower(),
            'dataset_sha256': report['csv_sha256'],
        }) as run:
            mlflow.log_params({'model_family': 'logistic_regression' if name != 'constant' else 'constant',
                               'label': 'closed_after_72h', 'threshold': str(scores['threshold'])})
            mlflow.log_metrics({key: float(value) for key, value in scores.items() if key in METRIC_FIELDS})
            for season, values in report['validation_by_season'].items():
                season_scores = values[name]
                mlflow.log_metrics({f'{season}_{key}': float(value) for key, value in season_scores.items()
                                    if key in ('average_precision_pr_auc', 'roc_auc', 'brier_score', 'f1', 'precision', 'recall')})
            mlflow.log_artifact(str(args.validation_report), artifact_path='development_evidence')
            if name == report['selected_model']:
                mlflow.log_artifact(str(args.model_dir / 'metadata.json'), artifact_path='saved_model')
                mlflow.log_artifact(str(model_path), artifact_path='saved_model')
            run_ids[name] = run.info.run_id
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt = {'status': 'NYC311_MLFLOW_HISTORICAL_IMPORT_COMPLETED',
               'note': 'Retrospective logging of prior completed model comparison; no model fitting or test scoring occurred',
               'report_sha256': sha(args.validation_report), 'dataset_sha256': report['csv_sha256'],
               'model_sha256': metadata['model_sha256'],
               'tracking_uri': tracking_uri,
               'experiment': args.experiment, 'run_ids': run_ids}
    args.receipt.write_text(json.dumps(receipt, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
