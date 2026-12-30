import pickle
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd
from app import app
from src.FlightPricePrediction.pipeline.Training_pipeline import train_model, publish_pipeline

FORM = dict(airline="SpiceJet", source_city="Delhi", destination_city="Mumbai",
            departure_time="Morning", arrival_time="Night", stops="zero",
            classs="Economy", duration=2, days_left=4)


class FareTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        self.client = app.test_client()

    def test_failed_publication_keeps_previous_bundle(self):
        publish_pipeline("previous")
        bundle = Path("Artifacts/Pipeline.pkl")
        original = bundle.read_bytes()
        with patch("os.replace", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                publish_pipeline("new")
        self.assertEqual(bundle.read_bytes(), original)
        self.assertEqual(list(bundle.parent.iterdir()), [bundle])

    def test_corrupt_bundle_fails_closed(self):
        Path("Artifacts").mkdir()
        Path("Artifacts/Pipeline.pkl").write_bytes(b"truncated")
        self.assertEqual(self.client.post("/", data=FORM).status_code, 503)

    def test_invalid_inputs(self):
        for change in [{ "duration": "nan"}, {"days_left": -1}, {"airline": "other"},
                       {"destination_city": "Delhi"}, {"days_left": "1.5"}]:
            self.assertEqual(self.client.post("/", data=FORM | change).status_code, 400)

    def test_unavailable(self):
        self.assertEqual(self.client.post("/", data=FORM).status_code, 503)
        with patch("app.PredictPipeline.predict", return_value=[float("nan")]):
            self.assertEqual(self.client.post("/", data=FORM).status_code, 503)

    @patch.dict(os.environ, MLFLOW_TRACKING_URI="")
    def test_holdout_and_serving(self):
        rows = [FORM | dict(days_left=i, duration=i % 5 + 1, price=5000-i*20)
                for i in range(80)]
        pd.DataFrame(rows + rows[:1]).to_csv("rows.csv", index=False)
        report = train_model("rows.csv")
        self.assertEqual((report["train_rows"], report["test_rows"]), (64, 16))
        self.assertEqual(len(report["validation_mae"]), 6)
        self.assertEqual(report, train_model("rows.csv"))
        self.assertEqual(self.client.post("/", data=FORM).status_code, 200)
        bundle = Path("Artifacts/Pipeline.pkl")
        model = pickle.loads(bundle.read_bytes())
        for filename, stage in zip(("Preprocessor.pkl", "Model.pkl"), model):
            (bundle.parent / filename).write_bytes(pickle.dumps(stage))
        bundle.rename(bundle.with_suffix(".previous"))
        self.assertEqual(self.client.post("/", data=FORM).status_code, 200)
        bundle.write_bytes(b"corrupt")
        self.assertEqual(self.client.post("/", data=FORM).status_code, 503)
        held = pd.read_csv("Artifacts/Test_data.csv").days_left
        for i in held:
            rows[i]["price"] += 10000
        pd.DataFrame(rows).to_csv("rows.csv", index=False)
        changed = train_model("rows.csv")
        self.assertEqual(report["validation_mae"], changed["validation_mae"])
        self.assertNotEqual(report["mae"], changed["mae"])
