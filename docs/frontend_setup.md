# Local prediction interface

The React frontend has three views: Predict, Explore and Model evaluation. The dataset dropdown switches between the Olist historical order lookup, NASA simulated engine lookup and NYC completed-case development classifier.

It serves local research examples. It does not connect to a commercial order-management system or real engines, and the NYC prospective pilot has a separate evaluation target.

## Review the results without models

The evidence-only build supports the Explore and Model evaluation views without any backend. It does not send prediction or readiness requests. From a clean clone:

```powershell
cd frontend
npm ci
npm run build:review
npm run preview:review
```

Open http://127.0.0.1:4173/. The build creates a separate ignored `frontend/dist-review/` directory. It checks that the public directory contains only the aggregate evidence snapshot and that the build has the expected static files. Vite preview is for local checking, not public hosting. See the [deployment readiness review](deployment_readiness.md) before publishing the build.

## Start the local demo

Once the two backend images, Olist experiment environment, frontend dependencies and trusted local data/model files are available, the launcher starts all four services from one terminal. It uses the existing model environments; it does not install dependencies or train models at startup. Olist still fits the verified historical fold in memory when first asked for a prediction.

Prepare the images and frontend dependencies using the commands further down this guide. In Docker Desktop, use Linux containers. Stop any earlier manually started services on ports 5173 and 18081–18083 before starting the launcher. Leave the separate NYC prospective pilot running.

From the repository root, set the metadata digests retained from the two model releases (not hashes newly computed from an untrusted model directory):

```powershell
$env:NYC311_METADATA_SHA256 = Read-Host "Enter the trusted NYC metadata SHA-256"
$env:NASA_METADATA_SHA256 = Read-Host "Enter the trusted NASA metadata SHA-256"

python -B scripts/run_local_demo.py --check
python -B scripts/run_local_demo.py
```

The default paths match the Windows worktree layout used in this repository. For other layouts, set the following variables before running the launcher:

| Environment variable | Default location |
| --- | --- |
| `OLIST_DATA_DIR` | `../applied_ml_starter/local_data/olist_raw` |
| `OLIST_PYTHON` | `../test-client-compatibility/.venv-experiments/Scripts/python.exe` (or `bin/python` on Linux) |
| `NYC311_MODEL_DIR` | `../applied_ml_starter/local_data/nyc311_dev_model_v1` |
| `NASA_ARCHIVE` | `~/Downloads/CMAPSSData.zip` |
| `NASA_MODEL_DIR` | `../nasa-remaining-life/local_data/nasa_models/v1` |

Defaults are relative to the repository directory except the archive in Downloads. Use absolute paths for overrides. The launcher uses the existing `nyc311-development-api:local` and `nasa-rul-lookup:local` image tags. Rebuild them when the relevant image source or dependencies change. It never pulls or builds images automatically.

The `--check` option validates required files, trusted metadata digests, unused ports, installed dependencies and local image availability without starting services. The backend services verify their own data and model artifacts at runtime. The launcher waits for each service to be ready, checks the NYC choices and NASA catalog, then starts Vite and verifies the proxied readiness routes. During startup, a temporary connection refusal or disconnect before HTTP response headers can be retried within the readiness deadline. An HTTP error, interrupted response body or invalid response fails the launch. When it prints `LOCAL_DEMO_READY`, open http://127.0.0.1:5173/. All ports bind to loopback. NASA mounts only the required source modules, archive and saved model as read-only files.

Press Ctrl+C **in the launcher terminal** to stop its services. Startup errors or unexpected service exits also trigger cleanup. Logs are kept in the ignored `local_data/demo_runs/` directory. The launcher records its own unique container names and checks ownership labels before removing them. It does not stop pre-existing services or the prospective pilot. An abrupt machine or launcher termination can leave processes or containers running; if a port is occupied on restart, inspect the previous processes yourself before stopping anything. To list launcher containers, run `docker ps -a --filter label=applied-ml.local-demo.session`.

The individual commands below remain available for troubleshooting and for running only one service.

## Frontend

Node.js 22.12 or later (Node 24 is used in CI) and npm are needed for the frontend. From the repository root:

```powershell
cd frontend
npm ci
npm test
npm run build
npm run dev
```

Open http://127.0.0.1:5173/. The Vite development server binds to loopback. Its file access is restricted to the frontend folder. It forwards only the three configured local API prefixes:

| Dataset | Local backend |
| --- | --- |
| NYC 311 | http://127.0.0.1:18081 |
| Olist | http://127.0.0.1:18082 |
| NASA C-MAPSS | http://127.0.0.1:18083 |

A dataset whose service has not started shows an unavailable state. The Explore and Model evaluation tabs still use the aggregate evidence snapshot. The frontend does not generate placeholder predictions.

The following startup commands are for the existing Windows worktree layout. Adjust the model and archive paths if your local files are elsewhere. Run each backend in a separate PowerShell terminal from the repository root.

## Olist order ID lookup

The Olist service checks the exact source CSV hashes and rebuilds the chosen model on the historical training fold for the requested order. It checks validation counts, archived AP/AUC/Brier and the top-10% workload and captured hits before using the fold. Model scores are cached in memory for the process. The actual delivery date is used for historical eligibility and earlier mature training labels; the requested order's outcome is not passed as a prediction feature.

Only eligible orders within the five original validation months can be scored. The review flag is a relative ranking within that historical month. It is not a calibrated binary forecast for a new checkout. The archived outcome can be revealed separately. The example selector offers the highest-, middle- and lowest-ranked orders in the May 2018 validation cohort. Selection uses scores only, not recorded outcomes.

```powershell
$env:OLIST_DATA_DIR = (Resolve-Path "..\applied_ml_starter\local_data\olist_raw").Path
$python = "..\test-client-compatibility\.venv-experiments\Scripts\python.exe"
& $python -B -m uvicorn portfolio_olist_api:app --host 127.0.0.1 --port 18082
```

Use an environment compatible with the historical model. The service refuses aggregate replay differences. No runs, raw rows or models are written to the existing experiment database.

## NASA engine lookup

The service reads only the verified official test trajectories and loads the independently pinned saved model bundle. The engine ID is scoped to FD001–FD004. The verified test archive supplies the engine choices and maximum observed cycle for each engine. When the operating cycle is omitted, it uses the last observed cycle. A supplied cycle must exist in the archive; only that prefix is passed to the predictor. The first 20 cycles are required for the boosted prediction, otherwise the historical age fallback is used. Extrapolation and interval inconsistency flags appear alongside the answer. Test RUL answer files are not read for this interface.

Build a separate lookup image from the already verified NASA benchmark image:

```powershell
Get-Content -Raw Dockerfile.nasa-lookup |
    docker build --platform linux/amd64 --tag nasa-rul-lookup:local -
```

The NASA dependency image `nasa-rul-development:local` must already exist; see [NASA reproduction](nasa_remaining_life.md). The lookup image adds FastAPI and Uvicorn and leaves the reference estimator packages intact.

```powershell
$repo = (Get-Location).Path
$data = "$HOME\Downloads\CMAPSSData.zip"
$model = (Resolve-Path "..\nasa-remaining-life\local_data\nasa_models\v1").Path
$pin = Read-Host "Enter the trusted NASA metadata SHA-256"
docker run --rm --platform linux/amd64 --publish 127.0.0.1:18083:8000 `
    --mount "type=bind,source=$repo,target=/app,readonly" `
    --mount "type=bind,source=$data,target=/data/CMAPSSData.zip,readonly" `
    --mount "type=bind,source=$model,target=/models/v1,readonly" `
    --env NASA_ARCHIVE=/data/CMAPSSData.zip `
    --env NASA_MODEL_DIR=/models/v1 `
    --env "NASA_METADATA_SHA256=$pin" `
    nasa-rul-lookup:local
```

The trusted digest must be the one retained from the original model training output. Do not load untrusted Joblib files.

## NYC 311 development API

Use the existing Docker image and trusted release metadata. See [NYC model release checks](nyc311_release_check.md).

```powershell
$model = (Resolve-Path "..\applied_ml_starter\local_data\nyc311_dev_model_v1").Path
$pin = Read-Host "Enter the trusted NYC metadata SHA-256"
docker run --rm --platform linux/amd64 --publish 127.0.0.1:18081:8000 `
    --mount "type=bind,source=$model,target=/models/nyc311_dev_model_v1,readonly" `
    --env "NYC311_METADATA_SHA256=$pin" nyc311-development-api:local
```

If the image is missing, build it from the repository Dockerfile with `docker build --tag nyc311-development-api:local .`. The form sends the usual NYC local timestamp and categorical fields to the existing API. Category choices come from the fitted encoder, with manual entry available if those choices cannot be retrieved. Rebuild the NYC image after changing its API code. The result is conditional on the historical completed-case training population.

## Evidence and verification

The frontend reads only aggregate `frontend/public/evidence.json` for the comparison views. Its date is 15 December 2026. The NYC results come from the archived March/September 2025 replay and the smoothing sensitivity diagnostic. Olist uses the five original development folds and the state-and-promise-band screening (690 hits versus 643 at 3,227 review slots for 10%). NASA uses the frozen 707-endpoint evaluation reported in [the case study](nasa_remaining_life.md). No raw records or binaries are bundled with the frontend.

The Python suite checks synthetic lookup contracts. Frontend tests check input validation and interpretation. Browser tests use intercepted synthetic responses, including unavailable services, invalid IDs, switching datasets and mobile layout. Run them with:

```powershell
cd frontend
npx playwright install chromium
npm run test:browser
```

The browser tests start and stop their own Vite development server and build an evidence-only preview under a subdirectory. Stop any manually running frontend or reviewer preview first (ports 5173 and 4173). Actual data and model verification remain separate local checks. Stop the local backend terminals with Ctrl+C when finished.
