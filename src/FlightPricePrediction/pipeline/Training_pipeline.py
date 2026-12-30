import hashlib
import json
import os
from tempfile import TemporaryDirectory
from pathlib import Path

import pandas as pd
from ..components.Data_ingestion import DataIngestion
from ..components.Model_trainer import fit_model
from ..components.Model_evaluation import evaluate
from ..utils.utils import save_object


def publish_pipeline(model):
    directory = Path("Artifacts")
    directory.mkdir(exist_ok=True)
    # Keep staging on the same filesystem. Readers open one complete version.
    with TemporaryDirectory(dir=directory) as stage:
        candidate = Path(stage) / "Pipeline.pkl"
        save_object(candidate, model)
        os.replace(candidate, directory / candidate.name)


def train_model(path):
    train_path, test_path = DataIngestion().initiate_data_ingestion(path)
    train = pd.read_csv(train_path)
    model, winner, scores = fit_model(train)
    report = evaluate(model, train, pd.read_csv(test_path))
    report.update(selected=winner, validation_mae=scores, seed=42,
                  sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
    payload = json.dumps(report, indent=2, allow_nan=False)
    publish_pipeline(model)
    Path("Artifacts/metrics.json").write_text(payload, encoding="utf8")
    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow
        with mlflow.start_run():
            mlflow.log_param("model", winner)
            mlflow.log_metrics({k: report[k] for k in ("median_mae", "mae", "rmse", "r2")})
    return report


if __name__ == "__main__":
    print(train_model("Notebook_Experiments/Data/data.csv"))
