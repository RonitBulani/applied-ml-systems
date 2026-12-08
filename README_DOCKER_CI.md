# NYC 311 Docker and CI — development-only

Copy `Dockerfile`, `.dockerignore`, `requirements-api.txt`, `requirements-ci.txt`, and `.github/workflows/tests.yml` into the root of your existing `applied_ml_starter` directory, preserving `.github/workflows/`.

The Docker image includes only `predict_nyc311.py` and `nyc311_api.py` plus dependencies; **it does not include training data or the saved model**. The model must be mounted read-only at `/models/nyc311_dev_model_v1`.

## Test and build locally (PowerShell)

```powershell
python -m pip install -r requirements-ci.txt
python -m unittest discover -s tests -v
docker build -t nyc311-development-api:local .
```

## Start the container with the locally saved model

From your project root, with Docker Desktop running:

```powershell
$modelPath = (Resolve-Path .\local_data\nyc311_dev_model_v1).Path
# Stop your earlier uvicorn process first so port 8000 is free.
docker run --rm --name nyc311-development -p 127.0.0.1:8000:8000 --mount "type=bind,source=$modelPath,target=/models/nyc311_dev_model_v1,readonly" nyc311-development-api:local
```

In another PowerShell session:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/ready
$body = Get-Content .\example_request.json -Raw
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType application/json -Body $body | ConvertTo-Json -Depth 5
```

Expected `POST /predict` score for the existing sample: `probability_over_72h: 0.474432`, `predicted_over_72h: true`. The `/ready` route should return 503 if the model is absent or incompatible. `/health` only reports service health.

## CI

The GitHub Actions workflow runs the existing tests and builds the Docker image without access to any private datasets or model file. It verifies `/health` is available and `/ready` returns 503 without a mounted model; it **does not** claim end-to-end model inference in CI.

Before pushing, verify your project `.gitignore` excludes `local_data/`, `*.joblib`, `.venv/`, `mlflow.db`, and any local tracking stores. Never commit the model or raw 311 pages.

This local service is for demonstration only: no authentication, rate limits or production monitoring. Do not expose it publicly. Completed-case selection bias and creation-time field provenance are unresolved.
