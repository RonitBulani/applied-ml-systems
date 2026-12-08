import json
import tempfile
import unittest
from pathlib import Path
from import_nyc311_mlflow import prepare, sha

class PreparationTests(unittest.TestCase):
    def test_valid_artifact_and_mismatches(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d); modeldir=base/'model'; modeldir.mkdir()
            model=(modeldir/'model.joblib'); model.write_bytes(b'dummy')
            metrics={'n': 10,'threshold':.4,'f1': .8}
            report={'status': 'NYC311_MULTISEASON_DEVELOPMENT_VALIDATION', 'csv_sha256':'abc',
                    'selected_model':'request_time_features','selected_threshold':.4,
                    'models':{'request_time_features':metrics}}
            metadata={'status':'NYC311_DEVELOPMENT_MODEL_SAVED','dataset_sha256':'abc',
                      'model_sha256':sha(model),'model_name':'request_time_features',
                      'threshold':.4,'reproduced_validation_metrics':metrics}
            rp=base/'report.json'; rp.write_text(json.dumps(report))
            mp=modeldir/'metadata.json'; mp.write_text(json.dumps(metadata))
            prepare(rp,modeldir)
            model.write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'SHA-256'):
                prepare(rp,modeldir)
            model.write_bytes(b'dummy')
            report['csv_sha256']='different'; rp.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'Dataset hash'):
                prepare(rp,modeldir)

if __name__ == '__main__':
    unittest.main()
