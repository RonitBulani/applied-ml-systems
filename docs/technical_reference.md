# Technical reference: Applied ML Systems

This document retains the detailed methods and command-line instructions from the original README. For the shorter project overview, start with the [main README](../README.md).

Three applied machine-learning case studies examine the path from raw data to reproducible evaluation and local inference.

- **NYC 311:** A completed-request closure-delay classifier, with data audits, chronological development validation, a saved model, and a **locally verified FastAPI/Docker prediction service**.
- **Olist:** A retrospective delivered-order lateness ranking study, with chronological folds, feature-provenance checks, **actual-fit MLflow experiments**, and an investigated calibration failure.
- **NASA C-MAPSS:** Remaining-life regression using simulated engine histories, verified saved models and retrospective MLflow evidence. See the [NASA case study and reproduction guide](nasa_remaining_life.md).
- **Shared utilities:** Tested file checksums and binary classification probability metrics. Dataset-specific targets, evaluation rules and model lifecycles remain separate.

**Scope:** NYC 311 inference is a local development demonstration, not a production service or an all-incoming-request model. Olist has no packaged inference model or API, and its probabilities are not deployment-ready. NASA inference is a local simulation research demonstration, with no validated real-world maintenance policy.

## NYC and Olist evidence walkthrough

Start with the [read-only, reproducible evidence walkthrough](portfolio_evidence_walkthrough.md). It combines already-generated NYC 311 and Olist evaluation reports into a checked local receipt; it does not retrain or rescore models. Review the [cross-dataset prediction-time and maturity gates](prediction_time_and_maturity_gates.md), [NYC monitoring decision](nyc311_monitoring_decision_record.md), and [Olist ranking readiness](olist_model_readiness_gate.md) for the decisions and remaining limitations.

**Repository status:** The development work was merged into `main` through pull request #1. The repository remains private until a separate publication decision. The [release review](portfolio_release_candidate_review.md) records what was checked before merging.

## NYC 311: predicting delayed closure

The first experiment predicts whether a **completed** 311 request took more than 72 hours to close. I chose 72 hours as an analytical threshold; it is **not an official NYC service-level agreement**.

Data comes from the [NYC Open Data 311 service requests dataset](https://data.cityofnewyork.us/resource/erm2-nwe9.json). The collector requests only selected fields and deliberately excludes incident addresses, names and exact coordinates.

The workflow is:

1. **Collect** requests in bounded date windows using ordered API pagination. Interrupted downloads can be resumed with `--resume`.
2. **Audit** the saved JSONL pages against their manifests, record counts and SHA-256 checksums.
3. **Prepare** a completed-case dataset. Records with inconsistent closure information or without a confirmed closed status are excluded.
4. **Train and compare** a constant-rate baseline, a complaint-type logistic regression model and a logistic regression model with additional request fields.
5. **Save and serve** the selected development model, including its feature order, threshold and checksum, through a local command-line interface or FastAPI.
6. **Track** the earlier experiment results in MLflow. These were imported retrospectively rather than produced by MLflow-managed training runs.

The selected model uses complaint type, borough, submission channel and the hour, weekday and month derived from the creation timestamp. Agency is not used by the model.

## Data and evaluation

Five complete seven-day collection windows were used: March and September 2024, March and September 2025, and September 2026.

| Stage | Records |
| --- | ---: |
| Collected across the five windows | 331,827 |
| Retained in the completed-case dataset | 323,977 |
| Excluded by the preparation rules | 7,850 |
| Closures taking more than 72 hours (retained cases) | 82,046 |

The current **multiseason development experiment** trains on March and September 2024 (125,662 cases) and validates on March and September 2025 (129,783 cases). Its model and classification threshold were selected using the 2025 validation period. September 2026 was included in the combined dataset for integrity checks but was **not used to fit, score or select this multiseason model**.

| Model | Validation average precision | ROC-AUC | F1 |
| --- | ---: | ---: | ---: |
| Constant-rate baseline | 0.233 | 0.500 | 0.378 |
| Complaint type only | 0.803 | 0.946 | 0.788 |
| Additional request features | **0.812** | **0.948** | **0.794** |

The selected model uses a **0.40** classification threshold. The saved model reproduced the validation metrics before it was packaged.

Complaint type explains most of the model's performance. Additional fields improved average precision only slightly, although category-level checks identified some differences within complaints such as Street Condition and Noise. I don't interpret the high overall scores as evidence that the model can reliably identify difficult cases in every service workflow.

An earlier, separate experiment scored September 2026. As a result, that period is **no longer an untouched test set**. A fresh evaluation period is needed for further model development.

## Olist: retrospective late-delivery risk ranking

The Olist case study predicts whether an **eventually delivered order** arrived after its estimated delivery **calendar date**. Of 99,441 archival orders, 96,470 satisfy its delivered-case eligibility policy, with 6,534 late deliveries. This is not an all-purchase prediction target, and there is no verified source snapshot date.

Five chronological development validation months (September and November 2017; January, March and May 2018) use a 45-day reference purchase gap and require training deliveries to complete before each validation start. **June–August 2018 was examined in an earlier experiment and is no longer untouched.**

| Model | Mean development ROC-AUC | Mean average precision | Mean Brier |
| --- | ---: | ---: | ---: |
| Purchase time + customer state | 0.618 | 0.149 | 0.088964 |
| Plus provisional delivery promise | 0.647 | 0.166 | 0.087969 |
| Plus provisional cart and promise | **0.665** | **0.172** | **0.087893** |

The combined model recalls approximately **23.6%** of late deliveries among the highest-risk 10% of retrospective eligible orders. Its probabilities are unstable across months; it is a **research ranking candidate, not a calibrated operational model**.

A further temporal sigmoid calibration experiment **worsened** Brier score and calibration error. A maturity audit explained why: only 116 of 1,952 eventual late deliveries in the relevant preceding-month purchase cohorts had completed by the corresponding historical cutoff. We retained the negative result rather than choosing another calibrator against the same biased cohort.

The Olist v2 experiment `olist-delivery-v2-actual-training` fits three models **inside MLflow runs**. This differs from the earlier Olist and NYC 311 retrospective MLflow imports. The source CSVs, historical JSON results and SQLite tracking database remain local and outside Git. There is **no Olist model-serving endpoint**.

Read the [full Olist technical case study](olist_case_study.md), [purchase-time feature contract](olist_purchase_time_feature_contract_v1.md) and [negative calibration analysis](olist_temporal_calibration_negative_result.md). Original dataset links, attribution and unresolved licence/provenance requirements are documented in [data sources and provenance](data_sources_and_provenance.md).

See [Checking Olist training records](olist_tracking.md) for the synthetic trial, evidence checks and receipt recovery procedure.

### Reproducing Olist development training

For a fresh, isolated experiment environment, see the [local reproducibility guide](local_reproducibility_and_docker_smoke.md). It documents optional MLflow dependencies separately from the API environment. **Do not upgrade or rerun against your existing MLflow database just to reproduce an already logged experiment.**

With the public Olist raw CSVs placed under `local_data/olist_raw` and an **existing** local `local_data/mlflow.db`, run the following **only if this exact fingerprint has not already been recorded**:

```powershell
python train_olist_mlflow_v2.py --data-dir .\\local_data\\olist_raw --tracking-db .\\local_data\\mlflow.db --receipt .\\local_data\\olist_v2_mlflow_training_receipt.json
```

The command refuses duplicate receipts and duplicate data/configuration fingerprints. New runs do not overwrite prior experiments or log raw order records.

## Code reuse: what is actually shared

The `ml_common/integrity.py` utility supplies a chunked SHA-256 file digest and is used by both Olist's v2 training source manifest and NYC 311's training-dataset checksum validation. Dataset-specific validation remains separate; only the checksum implementation is shared. NYC 311's local inference service and Docker image retain their existing independent model-file verification. Both applications also use `ml_common/metrics.py` for the same average-precision, ROC-AUC and Brier calculations. Their public report fields remain intentionally different (`average_precision_pr_auc` in NYC 311, `average_precision` in Olist), and NYC 311 retains its threshold-based classification metrics and single-class ROC-AUC behaviour. Regression tests lock the existing schemas and representative values. Their outcome definitions, selection rules, temporal folds, features and serving maturity remain project-specific; this is a small shared utility layer, **not** a unified ML framework.

## Run it locally

The commands below assume you are in the repository root and have Python installed. The saved model and collected records are **not included** in Git; they must be generated locally or provided from your own trusted local copies.

Install the inference and test dependencies:

```powershell
python -m pip install -r requirements-ci.txt
python -m unittest discover -s tests -v
```

The collector is read-only and does nothing until `--execute` is supplied. For a one-day collection:

```powershell
python collect_nyc311.py --start 2025-09-01 --end 2025-09-02 --output local_data/nyc311_2025_09_01 --max-rows 0 --execute
python audit_collected_nyc311.py --collection local_data/nyc311_2025_09_01
```

If a download is interrupted, repeat the same collection command **with `--resume`**, keeping the existing output directory. Each new complete time window should use its own directory.

To build a completed-case dataset, pass one or more **complete, disjoint** collection directories:

```powershell
python build_nyc311_training.py --collection local_data/nyc311_2025_09_01 --output-dir local_data/closed_cohort_example
```

The multiseason training and model-saving scripts expect the exact five windows described above. After collecting and combining those windows, they can be run as follows:

```powershell
python train_nyc311_multiseason.py --dataset-dir local_data/closed_cohort_multiseason --output local_data/nyc311_multiseason_validation.json
python save_nyc311_model.py --dataset-dir local_data/closed_cohort_multiseason --validation-report local_data/nyc311_multiseason_validation.json --output-dir local_data/nyc311_dev_model_v1
```

The model-saving step refuses to overwrite an existing output directory.

### Local prediction and API

Use a trusted model in `local_data/nyc311_dev_model_v1`. Before running the CLI or starting the API, [set `NYC311_METADATA_SHA256`](nyc311_release_check.md) in PowerShell.

Supply `created_date` in New York local time, for example `2025-09-03T14:30:00`. The API rejects dates without a time, timestamps with a UTC offset and local times that occur twice or are skipped when the clocks change.

```powershell
python predict_nyc311.py --model-dir local_data/nyc311_dev_model_v1 --input example_request.json
python -m uvicorn nyc311_api:app --host 127.0.0.1 --port 8000
```

Use `http://127.0.0.1:8000/docs` to inspect the API. It exposes `GET /health`, `GET /ready` and `POST /predict`. The example request returns a delayed-closure probability of approximately **0.474432** under the saved development model, above the 0.40 threshold.

### Docker

[Set the metadata hash](nyc311_release_check.md) in the current session before running either Docker example. The [smoke test](local_reproducibility_and_docker_smoke.md) uses port 18080 and removes the temporary container after the check.

The Docker image contains the API code and its dependencies, **not** the dataset or model. Build it and mount a locally generated, trusted model directory read-only:

```powershell
docker build -t nyc311-development-api:local .
$modelPath = (Resolve-Path .\local_data\nyc311_dev_model_v1).Path
docker run --rm --env NYC311_METADATA_SHA256 --name nyc311-development -p 127.0.0.1:8000:8000 --mount "type=bind,source=$modelPath,target=/models/nyc311_dev_model_v1,readonly" nyc311-development-api:local
```

The container is intended for **localhost development**, not public deployment.

### MLflow

The existing model comparison was imported into a local SQLite-backed MLflow experiment named `nyc311-completed-case-development`. To repeat the import using the saved validation report and model:

```powershell
python -m pip install mlflow
python import_nyc311_mlflow.py --validation-report local_data/nyc311_multiseason_validation.json --model-dir local_data/nyc311_dev_model_v1
python -m mlflow ui --backend-store-uri sqlite:///local_data/mlflow.db --host 127.0.0.1 --port 5000
```

The import records a receipt and refuses duplicate runs if that receipt already exists. MLflow is tracking earlier evidence here; it isn't responsible for training this model.

## Tests and repository contents

The `tests/` directory covers collector resumption, manifest and checksum guards, label handling, model input validation, mocked API behaviour and MLflow import checks. The GitHub Actions workflow in `.github/workflows/tests.yml` runs the tests and builds the Docker image in a clean environment. Its container smoke test checks service health and expected unavailability **without** a mounted model; it does not test real model inference in CI.

The project still uses individual scripts in the repository root. It has not yet been reorganised into a shared multi-dataset package. Local datasets, MLflow databases, saved models and caches are excluded from Git.

## Limitations and next work

This is a **development study of completed requests**, not an operational delay prediction system for every incoming 311 report. Open requests are excluded from training, which introduces selection bias. The API provides data as observed when extracted; not every published field is proven to have held its current value when the request was created. The historical windows are limited to two weeks in each development year, rather than full-year coverage. Scores from this study should not be used to make real service decisions.

The Olist retrospective training and diagnostics are now implemented, but model saving, inference and all-purchase evaluation are not. Next work is a tested, incremental extraction of reusable integrity and evaluation helpers, better case-study navigation, and a final repository check without changing historical experimental evidence.
