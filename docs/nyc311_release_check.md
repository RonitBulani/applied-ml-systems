# Checking the saved NYC 311 model

The CLI and API check the SHA-256 hash of `metadata.json` against a value kept separately from the model directory. The metadata contains the expected hash of `model.joblib`. Both checks run before the model loads.

## Set the metadata hash

Use the hash from the independently reviewed record for your training run. Replace the placeholder below and run the command in the PowerShell session you will use for the CLI, API or Docker test.

```powershell
$env:NYC311_METADATA_SHA256 = 'REPLACE_WITH_REVIEWED_64_HEX_DIGEST'
```

Do not take the expected hash from the directory you are checking. Anyone who can replace both files could also supply a matching hash. Even a change in line endings changes the metadata hash.

When starting without a valid hash, the API can still respond to `/health`. Requests to `/ready` and `/predict` return HTTP 503. Restart the process after changing the model or hash because the API caches the loaded model.

## Check the original development model

Run this command from the repository root with the original files in `local_data/nyc311_dev_model_v1`. You can pass another directory as the first argument.

```powershell
python -I -B .\scripts\nyc_release_check.py
```

The script reads the files without loading the model. `NYC_RELEASE_FIELDS_MATCH` means the model hash and selected metadata fields match the original training record. Compare the candidate metadata hash with your separate record. A new training run needs its own review.

## Reproduce the environment

Docker uses `requirements-api-linux314.lock` for CPython 3.14 on Linux x86-64. The `python:3.14-slim` tag can change. Record the resolved base image digest and the built image ID alongside the Git commit, dependency lock, data hash, model hash, metadata hash and example response.

For local inference on Windows x64, run the following command in a clean CPython 3.14 virtual environment.

```powershell
python -m pip install --only-binary=:all: --require-hashes -r requirements-api-win314.lock
```

These files cover inference dependencies. Training, tests and experiment tracking use separate environments. Other platforms need their own reviewed packages.

## Compare predictions and recover from a failed check

Keep the previous service available while testing the candidate on a separate local port. Check readiness and compare the model hash and response with the saved record. For the original model, `example_request.json` returned `0.474432` and a positive decision at a threshold of `0.4`.

If the check fails, keep the previous service running or restart it with its recorded image, read-only model directory and reviewed metadata hash. Repeat the same check. If that also fails, leave prediction unavailable while you investigate.
