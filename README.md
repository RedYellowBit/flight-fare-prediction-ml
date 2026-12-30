# Flight fare prediction

A Flask form estimates a fare from route, cabin, timetable and booking lead time. Estimates use the training data's price units. This is an offline regression exercise without live airline inventory.

## Fare pipeline

```mermaid
flowchart TD
  CSV[Remove duplicate rows] --> Split[Seeded split]
  Split --> Train[Outer training rows]
  Train --> Select[Inner validation MAE]
  Select --> Fit[Refit winner on outer training rows]
  Split --> Test[Held-out fares]
  Test --> Report[Metrics and median baseline]
  Fit --> Report
  Fit --> Files[Atomic Pipeline.pkl snapshot]
  Files --> App[Flask form]
  App -->|Invalid input| Bad[400]
  App -->|Unavailable prediction| Down[503]
```

Training stages a fitted scikit-learn pipeline beside the target, then replaces Artifacts/Pipeline.pkl atomically. Flask opens one snapshot per request. An interrupted replacement leaves the previous pipeline available. Older installations without a bundle still load the legacy pair. A corrupt bundle returns 503. Metrics are written separately, so they can lag a release. Use a single training writer and keep DVC reproduction separate from the serving directory because DVC can clear outputs before rebuilding. Model selection happens offline. The automated suite checks that changing held-out labels leaves validation scores unchanged.

## Reproduce locally

Use Python 3.11 in an activated virtual environment at the repository root.

```sh
python -m pip install -r requirements.txt
python -m unittest
```

The tests generate temporary rows, retrain twice, perturb held-out labels and submit requests through Flask. Synthetic results say nothing about real fare accuracy.

For real training, supply your own authorized CSV at `Notebook_Experiments/Data/data.csv`. The repository contains a DVC pointer. The CSV and trained artifacts are absent. Required columns are airline, source_city, destination_city, departure_time, arrival_time, stops, classs (three s characters), duration in hours, days_left and price. Match the categories in app.py.

```sh
python -m src.FlightPricePrediction.pipeline.Training_pipeline
python app.py
```

Open http://localhost:8080/. For Docker, mount the trusted local Artifacts directory read-only at /app/Artifacts. Never load untrusted pickle files. Missing or unusable models return HTTP 503. Invalid form values return 400.

## Evaluation

CSV -> remove index and duplicates -> 80/20 split -> inner training/validation split -> lowest validation MAE -> refit on the outer training rows -> held-out evaluation.

Each candidate learns preprocessing from the inner training rows. Artifacts/metrics.json records the input hash, seed, split sizes, validation scores, final MAE, RMSE, R-squared and training-median baseline MAE. A random row split can include similar routes in both sets. It does not measure future pricing drift. Historical notebook results are separate from this pipeline.

The historical DVC lock predates the bundle. Regenerate it with authorized training data. Optional tools are installed separately. DVC can run the training stage. Install MLflow and explicitly set MLFLOW_TRACKING_URI only if you want to log metrics.
