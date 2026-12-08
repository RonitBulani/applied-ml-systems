# NYC 311 MLflow SQLite tracking fix

Replaces the previous filesystem-backed MLflow import script. Copy `import_nyc311_mlflow.py` into your `E:\applied-ml-systems\applied_ml_starter` folder, replacing the old version. No retraining is involved; only historical development metrics are logged.

From the project directory in PowerShell:

```powershell
python import_nyc311_mlflow.py `
  --validation-report local_data/nyc311_multiseason_validation.json `
  --model-dir local_data/nyc311_dev_model_v1
```

Expected output contains `NYC311_MLFLOW_HISTORICAL_IMPORT_COMPLETED`, `sqlite:///local_data/mlflow.db`, and three run IDs. A receipt at `local_data/nyc311_mlflow_import_receipt.json` prevents accidental duplicate imports.

Open in another terminal:

```powershell
python -m mlflow ui --backend-store-uri sqlite:///local_data/mlflow.db --host 127.0.0.1 --port 5000
```

Visit http://127.0.0.1:5000. Do not use the prior `--backend-store-uri ./local_data/mlruns` command. Keep the `local_data/` folder out of git. Importing the selected model logs a joblib artifact, which should only be loaded from trusted sources.
