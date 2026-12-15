import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import nasa_model as nasa
from nasa_benchmark import fit_estimators
from nasa_cmapss import Engine


def engine(length=20, unit=1, setting=0):
    return Engine("FD001", unit, ((setting, 0., 0.) + (1.,) * 21,) * length)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with threadpool_limits(limits=1):
            models = fit_estimators(np.zeros((20, 43)), np.arange(20))
        centers = np.full((43, 21), np.nan)
        centers[0] = 1.
        cls.entry = dict(centers=centers, lengths=np.array([30, 40]),
                         delta=2., estimators=models)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        with (self.path / nasa.MODEL_NAME).open("wb") as output:
            joblib.dump(dict.fromkeys(nasa.COUNTS, self.entry), output)
        self.metadata = dict(schema=nasa.SCHEMA, source_sha256=nasa.ARCHIVE_SHA256,
                             model_sha256=nasa.digest((self.path / nasa.MODEL_NAME).read_bytes()),
                             runtime=nasa.runtime(), subsets=dict.fromkeys(
                                 nasa.COUNTS, dict(fit_count=2, delta=2.)))
        self.pin = self.write_metadata()
        runtime_check = patch("nasa_model.check_runtime")
        runtime_check.start()
        self.addCleanup(runtime_check.stop)

    def write_metadata(self):
        raw = json.dumps(self.metadata).encode()
        (self.path / nasa.METADATA_NAME).write_bytes(raw)
        return nasa.digest(raw)

    def test_roundtrip_predictions(self):
        loaded = nasa.load_bundle(self.path, self.pin)
        before = nasa.predict_rows(self.entry, "FD001", [engine()])
        after = nasa.predict_rows(loaded["FD001"], "FD001", [engine()])
        self.assertEqual(before, after)

    @patch("nasa_model.joblib.load")
    def test_metadata_tampering_before_load(self, load):
        self.metadata["schema"] = "changed"
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "Metadata checksum mismatch"):
            nasa.load_bundle(self.path, self.pin)
        load.assert_not_called()

    @patch("nasa_model.joblib.load")
    def test_model_tampering_before_load(self, load):
        with (self.path / nasa.MODEL_NAME).open("ab") as output:
            output.write(b"changed")
        with self.assertRaisesRegex(ValueError, "Model checksum mismatch"):
            nasa.load_bundle(self.path, self.pin)
        load.assert_not_called()

    @patch("nasa_model.joblib.load")
    def test_runtime_mismatch_before_load(self, load):
        self.metadata["runtime"]["python"] = "other"
        with self.assertRaisesRegex(ValueError, "runtime mismatch"):
            nasa.load_bundle(self.path, self.write_metadata())
        load.assert_not_called()

    @patch("nasa_model.joblib.load")
    def test_unknown_schema_before_load(self, load):
        self.metadata["schema"] = "unknown"
        with self.assertRaisesRegex(ValueError, "Unexpected model metadata"):
            nasa.load_bundle(self.path, self.write_metadata())
        load.assert_not_called()

    def test_metadata_disagrees_with_payload(self):
        self.metadata["subsets"]["FD001"] = dict(fit_count=2, delta=5.)
        with self.assertRaisesRegex(ValueError, "Invalid model preprocessing"):
            nasa.load_bundle(self.path, self.write_metadata())

    def test_existing_directory_preserved(self):
        original = (self.path / nasa.MODEL_NAME).read_bytes()
        with self.assertRaises(FileExistsError):
            nasa.train_bundle(self.path / "no-data.zip", self.path)
        self.assertEqual((self.path / nasa.MODEL_NAME).read_bytes(), original)

    @patch("nasa_model.predict_estimators")
    def test_short_history_flags_and_no_prediction(self, predict):
        row, = nasa.predict_rows(self.entry, "FD001", [engine(19)])
        response = nasa.prediction_response(row)
        self.assertEqual(response["model"], 16)
        self.assertEqual(response["model_status"], "baseline_short_history")
        predict.assert_not_called()

    def test_extrapolation_and_outside_flags(self):
        row, = nasa.predict_rows(self.entry, "FD001", [engine(40)])
        response = nasa.prediction_response(row)
        self.assertEqual(response["model_status"], "extrapolation")
        self.assertEqual(response["unsupported"], 1)
        row[8] = row[12] + 1
        self.assertTrue(nasa.prediction_response(row)["point_outside_interval"])

    def test_unknown_setting(self):
        with self.assertRaisesRegex(ValueError, "Unseen operating setting"):
            nasa.predict_rows(self.entry, "FD001", [engine(setting=1)])

    def test_invalid_history(self):
        for engines in [[], [engine(unit=2)], [engine(length=0)],
                        [Engine("FD001", 1, ((0.,) * 23,) * 20)]]:
            with self.subTest(engines=len(engines)), self.assertRaises(ValueError):
                nasa.predict_rows(self.entry, "FD001", engines)

    def test_verification_needs_no_labels(self):
        dataset = io.BytesIO()
        with ZipFile(dataset, "w") as archive:
            row = "1 1 " + " ".join(["0"] * 24)
            archive.writestr("test_FD001.txt", row)
        source = self.path / "source.zip"
        source.write_bytes(dataset.getvalue())
        # Compute the known output for this synthetic one-cycle history.
        from csv import writer
        buffer = io.StringIO()
        out = writer(buffer, lineterminator="\n")
        out.writerow(nasa.HEADER)
        out.writerow(nasa.predict_rows(self.entry, "FD001", [engine(1)])[0])
        with patch.multiple(nasa, COUNTS={"FD001": 1},
                            ARCHIVE_SHA256=nasa.digest(dataset.getvalue()),
                            PREDICTIONS=nasa.digest(buffer.getvalue().encode())):
            self.assertEqual(nasa.verify_endpoints({"FD001": self.entry}, source),
                             nasa.PREDICTIONS)
