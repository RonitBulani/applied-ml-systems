"""Synthetic regression tests for identifier lookups and HTTP contracts."""

from datetime import datetime
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
import nyc311_api

import numpy as np
from fastapi.testclient import TestClient

from nasa_cmapss import Engine
from portfolio_nasa import NasaLookup
from portfolio_nasa_api import create_app as nasa_app
from portfolio_olist import OlistLookup, UnsupportedOrder
from portfolio_olist_api import create_app as olist_app
from evaluate_olist_windows import evaluate
from evaluate_olist_alert_budgets import top_budget


class OlistTests(unittest.TestCase):
    def fixture(self):
        keys = [str(i) * 32 for i in range(1, 6)]
        base, cases = [], []
        for i, key in enumerate(keys):
            purchase = datetime(2017, 1, 1) if i < 2 else datetime(2018, 5, i)
            delivery = datetime(2017, 2, 1) if i < 2 else datetime(2018, 6, 1)
            columns = ("SP", str(purchase.month), str(purchase.weekday()), "0")
            late = i % 2
            base.append((purchase, key, columns, late))
            cases.append((purchase, delivery, columns + (1., 1., 1., 1., 10.), late))
        return OlistLookup(base, cases), keys

    def test_order_identity_and_rank(self):
        lookup, keys = self.fixture()
        p = np.array([.3, .8, .2])
        y = lookup.y[2:]
        scores = evaluate(y, p)
        b = top_budget(y, p, .1)
        reference = (2, 3, int(y.sum()), scores["average_precision"], scores["roc_auc"],
                     scores["brier_score"], b["selected_rows"], b["late_in_selected"])
        with patch("portfolio_olist.fit_predict_binary", return_value=p) as fit, patch(
                "portfolio_olist.REFERENCE", {"2018-05": reference}):
            result = lookup.predict(keys[3])
            self.assertEqual(result["review_rank"], 1)
            self.assertTrue(result["flagged_for_review"])
            self.assertEqual(result["probability_late"], .8)
            self.assertTrue(result["observed_late"])
            self.assertEqual(lookup.example(), {"order_id": keys[3]})
            self.assertEqual(lookup.example("middle"), {"order_id": keys[2]})
            self.assertEqual(lookup.example("low"), {"order_id": keys[4]})
            self.assertFalse(lookup.predict(keys[4])["flagged_for_review"])
            fit.assert_called_once()
            _, train_x, train_y, valid_x = fit.call_args.args
            np.testing.assert_array_equal(train_y, [0, 1])
            self.assertEqual((len(train_x), len(valid_x)), (2, 3))

    def test_unknown_and_unsupported_order(self):
        lookup, keys = self.fixture()
        with self.assertRaises(KeyError):
            lookup.predict("a"*32)
        with self.assertRaises(UnsupportedOrder):
            lookup.predict(keys[0])

    def test_alignment_mismatch(self):
        lookup, _ = self.fixture()
        with self.assertRaises(ValueError):
            OlistLookup(lookup.base[::-1], lookup.cases)

    def test_wrong_reference_blocks_prediction(self):
        lookup, keys = self.fixture()
        with self.assertRaisesRegex(ValueError, "fold counts differ"):
            lookup.predict(keys[2])

    @patch("portfolio_olist.original_cases")
    def test_source_hash_mismatch_blocks_case_loading(self, loader):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "olist_customers_dataset.csv"
            path.write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                OlistLookup.load(temp)
        loader.assert_not_called()

    @patch("portfolio_olist_api.load_lookup", side_effect=ValueError("private path"))
    @patch.dict("os.environ", {"OLIST_DATA_DIR": "private"})
    def test_olist_unavailable_without_path_leak(self, _):
        with TestClient(olist_app()) as client:
            result = client.get("/ready")
            self.assertEqual(result.status_code, 503)
            self.assertNotIn("private", result.text)

    def test_olist_example_position(self):
        lookup = Mock()
        lookup.example.return_value = {"order_id": "a"*32}
        with TestClient(olist_app(lookup)) as client:
            self.assertEqual(client.get("/example").status_code, 200)
            lookup.example.assert_called_with("high")
            self.assertEqual(client.get("/example?position=low").status_code, 200)
            lookup.example.assert_called_with("low")
            self.assertEqual(client.get("/example?position=bad").status_code, 422)

    def test_olist_http_validation(self):
        lookup = Mock()
        lookup.predict.side_effect = KeyError("missing")
        with TestClient(olist_app(lookup)) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            self.assertEqual(client.post("/predict", json={"order_id":"a"*32}).status_code, 404)
            self.assertEqual(client.post("/predict", json={"order_id":"invalid"}).status_code, 422)
            self.assertEqual(client.post("/predict", json={"order_id":"a"*32,"target":0}).status_code, 422)
            lookup.predict.side_effect = UnsupportedOrder("outside validation")
            self.assertEqual(client.post("/predict", json={"order_id":"a"*32}).status_code, 422)


class NasaTests(unittest.TestCase):
    def fixture(self):
        engine = Engine("FD001", 7, tuple((0.,)*24 for _ in range(40)))
        return NasaLookup({"FD001": "entry"}, {"FD001": {7: engine}})

    @patch("portfolio_nasa.predict_rows")
    def test_catalog_exposes_only_ids_and_counts(self, predict):
        with TestClient(nasa_app(self.fixture())) as client:
            self.assertEqual(client.get("/catalog").json(),
                             {"subsets": {"FD001": [{"unit": 7, "available_cycles": 40}]}})
        predict.assert_not_called()

    @patch("portfolio_nasa.predict_rows")
    def test_prefix_and_requested_identity(self, predict):
        lookup = self.fixture()
        predict.return_value = [["FD001",1,25,0,0,10.,20.,30.,50.,30.,70.,25.,75.]]
        result = lookup.predict("FD001",7,25)
        self.assertEqual((result["unit"],result["age"],result["available_cycles"]),(7,25,40))
        entry, subset, engines = predict.call_args.args
        self.assertEqual((entry,subset),("entry","FD001"))
        self.assertEqual(len(engines[0].readings),25)
        self.assertEqual(engines[0].unit,1)

    @patch("portfolio_nasa.predict_rows")
    def test_invalid_cycle_never_predicts(self,predict):
        lookup = self.fixture()
        for value in (0,41,True,1.5):
            with self.assertRaises(ValueError):
                lookup.predict("FD001",7,value)
        with self.assertRaises(KeyError):
            lookup.predict("FD002",7)
        predict.assert_not_called()

    @patch("portfolio_nasa.load_bundle")
    def test_archive_hash_mismatch_blocks_model_loading(self, loader):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.zip"
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                NasaLookup.load(path, Path(temp), "0" * 64)
        loader.assert_not_called()

    @patch("portfolio_nasa_api.load_lookup", side_effect=ValueError("private path"))
    @patch.dict("os.environ", {"NASA_ARCHIVE": "private", "NASA_MODEL_DIR": "private",
                                "NASA_METADATA_SHA256": "0" * 64})
    def test_nasa_unavailable_without_path_leak(self, _):
        with TestClient(nasa_app()) as client:
            result = client.get("/ready")
            self.assertEqual(result.status_code, 503)
            self.assertNotIn("private", result.text)

    def test_nasa_http_validation(self):
        lookup=Mock()
        lookup.predict.side_effect=ValueError("cycle")
        with TestClient(nasa_app(lookup)) as client:
            self.assertEqual(client.get("/ready").status_code,200)
            self.assertEqual(client.post("/predict",json={"subset":"FD001","unit":7,"cycle":41}).status_code,422)
            self.assertEqual(client.post("/predict",json={"subset":"bad","unit":7}).status_code,422)
            self.assertEqual(client.post("/predict",json={"subset":"FD001","unit":True}).status_code,422)
            lookup.predict.side_effect=KeyError("unknown")
            self.assertEqual(client.post("/predict",json={"subset":"FD001","unit":999}).status_code,404)


class NycOptionsTests(unittest.TestCase):
    def test_fitted_choices_from_both_supported_pipeline_shapes(self):
        rows = np.array([["Noise", "QUEENS", "PHONE", "1", "2", "3"],
                         ["Street Condition", "BROOKLYN", "ONLINE", "4", "5", "6"]])
        models = [
            make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression()),
            Pipeline([("encode", ColumnTransformer([("categories", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), list(range(6)))])), ("model", LogisticRegression())]),
        ]
        for model in models:
            model.fit(rows.astype(object), [0, 1])
            with patch("nyc311_api.get_model", return_value=(model, {})):
                with TestClient(nyc311_api.app) as client:
                    result = client.get("/options")
                    self.assertEqual(result.status_code, 200)
                    self.assertEqual(result.json(), {
                        "complaint_type": ["Noise", "Street Condition"],
                        "borough": ["BROOKLYN", "QUEENS"], "channel": ["ONLINE", "PHONE"],
                    })

    @patch("nyc311_api.get_model", side_effect=ValueError("private path"))
    def test_options_failure_does_not_leak(self, _):
        with TestClient(nyc311_api.app) as client:
            response = client.get("/options")
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("private", response.text)
