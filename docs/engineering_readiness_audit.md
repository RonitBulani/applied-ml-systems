# Portfolio and engineering readiness audit (12 December 2026)

This is a repository implementation audit, not a new model validation or a claim of production readiness.

## Verified from source

- **NYC 311:** Local FastAPI and Docker inference code exists. Model artifacts are loaded from a trusted local directory and are not committed or bundled into the Docker image. Checksums, feature order and a development-model metadata status are validated before loading. API behaviour is tested with mocked models; CI builds the image and checks health and expected *unavailable* readiness without a model.
- **Olist:** Retrospective delivered-only order analysis has chronological folds, outcome-maturity rules, sensitivity checks and versioned evaluation documentation. `train_olist_mlflow_v2.py` fits models within MLflow runs; the prior retrospective-import experiment is separate. There is no saved Olist inference artifact or API, and probability calibration is not accepted.
- **Shared code:** `ml_common/integrity.py` is used by both training workflows; `ml_common/metrics.py` is used by NYC's metrics function and Olist's development `evaluate` function. The report schemas, threshold policies, data loaders and splitting rules intentionally remain separate. Existing schema regression tests cover representative values.
- **Dependencies:** `requirements-api.txt` pins the serving artifact's scikit-learn version to 1.7.2. `requirements-ci.txt` adds test-client HTTP dependencies. **MLflow is not installed by these files**; Olist's tracked training additionally requires an explicit local MLflow installation. The local Olist reports and tracking database are excluded from Git.
- **Documentation:** The README describes both cases, limitations and local commands; detailed Olist methods/feature-provenance/negative calibration reports are under `docs/`. The README must not claim all-order, fully point-in-time or untouched-final-test validation for either study.

## Limitations and ranked follow-up

1. **Reproducibility instructions** — document one supported way to install experiment dependencies, including MLflow, and check its compatibility with the existing local SQLite database. Do not automatically change/upgrade an established MLflow store to recreate earlier results.
2. **Local inference demonstration** — provide a validated screenshot or command transcript for the existing saved NYC 311 model and API. CI currently exercises only its health/readiness path *without* a model.
3. **Test quality** — the CI test count is a changing discovery result, not a fixed project property. In addition to passing unit tests, check that artifact-dependent integration paths are executed when trusted local artifacts exist.
4. **Source and provenance** — record dataset acquisition/versioning steps and rights/attribution. Olist's checkout-time cart and estimated-date provenance is provisional, and the archived snapshot time is unknown.
5. **Architecture** — do not advertise a generic train/serve framework. Shared metrics and checksums are working infrastructure; general pipeline/config/model lifecycle abstraction remains incomplete.

## Claims permitted in a portfolio

- Built and tested a **local NYC 311 FastAPI/Docker inference application** using a saved development classifier for retrospectively completed requests.
- Developed a **chronologically validated Olist delivery-risk ranking study**, with actual-fit MLflow experiment tracking and careful failure analysis of probability calibration.
- Extracted **shared checksums and probability metrics** with regression tests preserving application-specific report schemas.

## Claims not supported

- Production deployment or all-incoming-request validation.
- A fully reusable cross-dataset training/inference framework.
- A calibrated, purchase-time Olist prediction API.
- An untouched final evaluation period for the historical experiments.
