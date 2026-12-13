# Local reproducibility and integration verification

This guide separates **new experiments** from **existing historical tracking evidence**. Do not modify an established SQLite MLflow database just to re-create older results.

## Olist: dependencies and MLflow

Run tests against the existing Python installation after a pull:

```powershell
python -m unittest discover -s tests -v
python -m pip show scikit-learn numpy mlflow
```

The original NYC 311 Docker/API and CI dependency sets are `requirements-api.txt` and `requirements-ci.txt`. A distinct `requirements-experiments.txt` adds MLflow for **new experimental environments**, without modifying the API image.

For a **fresh, isolated environment** to explore the Olist code (not for re-importing old experiments):

```powershell
py -3.14 -m venv .venv-experiments
.\.venv-experiments\Scripts\python.exe -m pip install -r requirements-experiments.txt
.\.venv-experiments\Scripts\python.exe -m pip freeze > local_data\experiment_environment_freeze.txt
```

The environment above has not been asserted to match the old MLflow database's version. `requirements-experiments.txt` intentionally does not lock an unverified MLflow version. For *exact historical reproduction*, use the versions logged in the prior MLflow run plus the actual existing local environment. Back up the SQLite database and artifact directory before testing any MLflow upgrade against historical data. The trained Olist v2 model fingerprints and prior receipt already exist; avoid rerunning `train_olist_mlflow_v2.py` against the original database because it correctly rejects a duplicate.

Olist input raw CSVs belong in `local_data/olist_raw`. Only locally generated or trusted data should be used. The project does **not** provide a point-in-time Olist status snapshot, an all-orders target or an Olist inference service.

## NYC 311: Docker integration smoke test with a real saved model

The GitHub CI Docker job tests that the API container starts but is **not ready without a mounted model**. To verify actual model deserialization and a real `POST /predict`, use the local development model you generated previously.

Prerequisites:
- Docker Desktop running with Linux containers.
- Local model directory `local_data/nyc311_dev_model_v1` containing `metadata.json` and `model.joblib` created from your own trusted training workflow.
- Available local loopback port **18080**. This avoids the existing local API port 8000 and MLflow UI port 5000.

From repo root:

```powershell
git pull --ff-only origin feature/predictive-systems-v2
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke_nyc311_docker.ps1
```

The script builds `nyc311-development-api:local`, mounts the **existing** saved model read-only, starts a temporary container bound to `127.0.0.1:18080`, calls `GET /health`, `GET /ready` and `POST /predict` using `example_request.json`, checks probability bounds, model checksum consistency and decision threshold, and removes its own container on both success and failure.

Expected output contains **`NYC311_DOCKER_REAL_MODEL_SMOKE_PASS`**. Report the output and Docker logs if anything fails; do not automatically regenerate or overwrite model artifacts. If another process occupies port 18080, use:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke_nyc311_docker.ps1 -Port 18081
```

The API is development-only and represents a model trained on completed requests, not a validated public prediction service. Passing this smoke test verifies local integration, **not** generalisation, prospective reliability or production readiness.

## After these checks

Report the unit-test summary and JSON smoke result. If both pass, the code/data boundary, Docker entry point, saved model loading and local prediction path will have direct implementation evidence. The remaining work is documented portfolio review and source/provenance qualifications—not forced Olist deployment.
