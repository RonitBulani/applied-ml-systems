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

Olist input raw CSVs belong in `local_data/olist_raw`. Only locally generated or trusted data should be used. The project does **not** provide a point-in-time Olist status snapshot or an all-orders target. The [local lookup API](frontend_setup.md) reproduces scores for eligible historical orders; it is not a checkout-time inference service.

## NYC 311 Docker smoke test

The CI job checks that the container starts and reports that the model is unavailable. It also creates a temporary synthetic classifier inside the built image and checks real HTTP predictions, invalid inputs, the rejection of incorrect metadata pins and corrupted or missing models, and recovery after restarting with the original fixture.

Run the synthetic check locally without using any downloaded data or development model files.

```powershell
docker build --tag nyc311-development-api:local .
python -B scripts/smoke_nyc311_synthetic.py --docker nyc311-development-api:local
```

Expect `NYC311_SYNTHETIC_DOCKER_PASS`. The script uses a dynamically assigned loopback port, temporary model files and uniquely named containers. It removes the containers and fixture files when finished. The classifier is fitted to invented records solely for this API check.

The separate real-model test uses a saved development model to check the response to `example_request.json`.

Start Docker Desktop with Linux containers on x86-64. The script expects `metadata.json` and `model.joblib` in `local_data/nyc311_dev_model_v1`. Use files from a trusted training run. [Set the metadata hash](nyc311_release_check.md) in the same PowerShell session, then run the script from the repository root.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke_nyc311_docker.ps1
```

The script builds `nyc311-development-api:local`, mounts the model directory read-only and starts a temporary container on `127.0.0.1:18080`. It calls `/health`, `/ready` and `/predict`, then removes the container. Use `-Port 18081` if port 18080 is in use.

If the model is in a separate checkout, pass its directory relative to the repository root. For example, with a sibling checkout called `applied_ml_starter`, run the following command.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke_nyc311_docker.ps1 -ModelDir "..\applied_ml_starter\local_data\nyc311_dev_model_v1" -Port 18081
```

A successful run returns `NYC311_DOCKER_REAL_MODEL_SMOKE_PASS`. Compare the model hash, probability, threshold and decision with the record for that model. If they differ, keep the original files and investigate the discrepancy.

The model was trained on completed requests. This check tells you whether the container can serve the example request. Performance on newly submitted requests needs a separate evaluation.

## Automated experiment checks

The CI tracking job installs MLflow 3.18.1 in a disposable Python 3.14 environment with the test dependencies. It runs two scripts using synthetic inputs and separate temporary tracking directories.

```powershell
python -I -B scripts/check_olist_tracking.py
python -I -B scripts/check_nasa_tracking.py
```

The Olist test fits the existing models on invented orders and exercises duplicate-run protection, evidence verification and receipt recovery. The NASA test records invented aggregate metrics, verifies the saved MLflow evidence and checks rejection of duplicate directories and deliberately altered metrics. Neither test accesses the historical experiment database.

The NASA runtime job builds `Dockerfile.nasa` and runs the NASA unit tests with its isolated dependencies and networking disabled. It does not download C-MAPSS or run the official-endpoint benchmark in CI. For the locally verified simulation benchmark and saved-model replay, see [the NASA case study](nasa_remaining_life.md).
