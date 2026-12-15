import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import nasa_tracking as tracking


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.receipt = dict(source_sha256="a", metadata_sha256="b", model_sha256="c",
                            prediction_sha256="d", endpoints=707)
        point = dict(mae=1., rmse=2., over20=.1, double=3.)
        interval = dict(coverage=.8, below=.1, above=.1, width=5., score=6.)
        group = dict(baseline=point, model=point,
                     intervals=dict(base=interval, raw=interval, wide=interval))
        self.scores = dict(headline=dict(baseline=point, model=point, diff=0., ci=[-1., 1.]),
                           sets=dict.fromkeys(tracking.COUNTS, group))
        self.report = dict(verification=self.receipt, endpoint_archive_sha256="e",
                           split_sha256="f", evaluation_sha256="g", scores=self.scores)

    def test_evidence_import_without_labels_or_model_loading(self):
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as archive:
            archive.writestr("predictions.csv", b"dummy predictions")
            archive.writestr("split.json", b"dummy split")
            archive.writestr("first_score.json", json.dumps(
                dict(self.scores, utc="x", lock_sha256="x", score_sha256="x")))
        endpoint = self.root / "endpoint.zip"
        endpoint.write_bytes(buffer.getvalue())
        receipt_path = self.root / "verification.json"
        receipt_path.write_text(json.dumps(self.receipt))
        with patch.multiple(tracking, ENDPOINT_SHA256=tracking.digest(buffer.getvalue()),
                            PREDICTIONS=tracking.digest(b"dummy predictions"),
                            SCORES=tracking.digest(tracking.encode(self.scores))), patch(
                                "nasa_tracking.verification_receipt", return_value=self.receipt):
            result = tracking.evidence(self.root, endpoint, receipt_path, "b")
            self.assertEqual(result["scores"], self.scores)
            receipt_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "Verification receipt mismatch"):
                tracking.evidence(self.root, endpoint, receipt_path, "b")

    @patch("nasa_tracking.verification_receipt")
    def test_bad_endpoint_stops_before_bundle_check(self, receipt):
        source = self.root / "bad.zip"
        source.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Endpoint archive checksum"):
            tracking.evidence(self.root, source, self.root / "missing.json", "b")
        receipt.assert_not_called()

    @patch("nasa_tracking.client_for")
    def test_existing_directory_blocks_duplicate_import(self, client):
        with self.assertRaises(FileExistsError):
            tracking.record(self.root, self.report)
        client.assert_not_called()

    @patch("nasa_tracking.client_for")
    def test_failed_run_not_retried(self, get_client):
        client = get_client.return_value
        client.create_run.return_value.info.run_id = "run"
        client.log_param.side_effect = RuntimeError("simulated write failure")
        target = self.root / "tracking"
        with self.assertRaisesRegex(RuntimeError, "simulated"):
            tracking.record(target, self.report)
        client.set_terminated.assert_called_once_with("run", status="FAILED")
        self.assertFalse((target / tracking.RECEIPT).exists())
        with self.assertRaises(FileExistsError):
            tracking.record(target, self.report)

    @patch("nasa_tracking.client_for")
    def test_missing_database_does_not_initialize(self, client):
        with self.assertRaisesRegex(ValueError, "Tracking database missing"):
            tracking.verify(self.root, self.report)
        client.assert_not_called()

    def mock_finished(self, client):
        params, metrics = tracking.params_metrics(self.report)
        (self.root / "mlflow.db").touch()
        (self.root / tracking.RECEIPT).write_text(json.dumps(
            dict(run_id="run", evidence_sha256=params["evidence_sha256"])))
        run = SimpleNamespace(info=SimpleNamespace(experiment_id="1", status="FINISHED",
                                                   lifecycle_stage="active"),
                              data=SimpleNamespace(params=params, metrics=metrics))
        client.get_run.return_value = run
        client.get_experiment.return_value.name = tracking.EXPERIMENT
        client.list_artifacts.return_value = [SimpleNamespace(path="evidence.json", is_dir=False)]
        artifact = self.root / "downloaded.json"
        artifact.write_bytes(tracking.encode(self.report))
        client.download_artifacts.return_value = str(artifact)
        return run, artifact

    @patch("nasa_tracking.client_for")
    def test_verified_run_and_metric_tampering(self, get_client):
        run, _ = self.mock_finished(get_client.return_value)
        self.assertEqual(tracking.verify(self.root, self.report), "run")
        run.data.metrics["model_mae"] = 999.
        with self.assertRaisesRegex(ValueError, "metrics mismatch"):
            tracking.verify(self.root, self.report)

    @patch("nasa_tracking.client_for")
    def test_unfinished_run_and_artifact_tampering(self, get_client):
        run, artifact = self.mock_finished(get_client.return_value)
        run.info.status = "FAILED"
        with self.assertRaisesRegex(ValueError, "run state"):
            tracking.verify(self.root, self.report)
        run.info.status = "FINISHED"
        artifact.write_text("{}")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            tracking.verify(self.root, self.report)
