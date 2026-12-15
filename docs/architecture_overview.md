# How Applied ML Systems is put together

The three case studies follow a similar path from source data to evaluation. NYC 311 has a saved model and a local prediction API. Olist remains a retrospective ranking study because the historical dataset cannot establish all the conditions needed for checkout-time use.

## Prediction demo and evidence-only review

The local launcher coordinates the three services and checks their readiness before starting the React frontend. Each service retains its own model, input contract and environment. Olist provides a historical lookup, not an operational checkout-time score.

```mermaid
flowchart LR
    Local["Local prediction view<br/>React and Vite :5173"]
    NYC["NYC FastAPI :18081<br/>Docker"]
    Olist["Olist FastAPI :18082<br/>Python"]
    NASA["NASA FastAPI :18083<br/>Docker"]
    SavedNYC["Trusted NYC model"]
    RawOlist["Verified delivered-order CSVs"]
    SavedNASA["Verified NASA archive<br/>and trusted model bundle"]
    Evidence["Committed aggregate evidence<br/>evidence.json"]
    Review["Evidence-only static reviewer<br/>local preview :4173"]

    Local --> NYC
    Local --> Olist
    Local --> NASA
    SavedNYC --> NYC
    RawOlist --> Olist
    SavedNASA --> NASA
    Evidence --> Local
    Evidence --> Review
```

All local services bind to loopback. The historical Olist lookup verifies the source bytes and fold-level results before returning scores. NASA uses the available simulated engine history and verifies its saved model before inference. The local launcher keeps the separate NYC prospective observation pilot outside its process management.

The evidence-only build reads aggregate results and offers no prediction forms or model-service requests. It needs neither the source data nor saved models. See the [frontend setup](frontend_setup.md) and [deployment readiness](deployment_readiness.md) guides.

## NYC 311 and Olist workflows

```text
NYC 311 public API                              Olist historical CSVs
       |                                                 |
Collect selected fields                         Audit orders, customers and items
       |                                                 |
Check manifests and file hashes                 Build delivered-order dataset
       |                                                 |
Build completed-case labels                     Define calendar-date lateness
       |                                                 |
Train on 2024 / validate on 2025                Compare five chronological folds
       |                                                 |
Compare logistic models                         Compare purchase-time features
       |                                                 |
Save selected development model                 Track fitted models in MLflow
       |                                                 |
Run local FastAPI / Docker                       Evaluate top-5% / top-10% alerts
       |                                                 |
Check subgroup calibration                      Investigate failed recalibration
       |                                                 |
Decision: INVESTIGATE                            Decision: research candidate
       |                                                 |
       +------------- Evidence walkthrough ---------------+
                  reads existing aggregate reports
```

## NASA C-MAPSS workflow

The NASA case study uses a separate regression pipeline.

1. `nasa_cmapss.py` checks the archive, engine identifiers, cycle order and sensor values.
2. `nasa_features.py` splits engines before fitting preprocessing and generates 43 features using the current age and the preceding 20 sensor readings.
3. `nasa_benchmark.py` fits point and quantile models, calibrates the intervals and reproduces the fixed endpoint evaluation.
4. `nasa_model.py` saves the fitted estimators, preprocessing centres and calibration adjustments. Inference verifies model bytes and metadata before loading a trusted artifact.
5. `nasa_uncertainty.py` examines interval coverage and directional errors. `nasa_tracking.py` records the archived scores and saved-model verification evidence in a separate MLflow store.

The [case study](nasa_remaining_life.md) includes the result, limitations and local commands. The historical NYC and Olist evidence walkthrough remains separate.

## NYC 311: from the API to a local model

I start by collecting selected fields from NYC Open Data with `collect_nyc311.py`. The collector saves paginated JSONL files and a manifest; `audit_collected_nyc311.py` checks counts and SHA-256 hashes. The collection can be resumed, but the public API is mutable, so these checks do not create a historical snapshot.

`build_nyc311_training.py` then filters for requests with confirmed closure information and builds a label for closures taking more than 72 hours. The training scripts compare a constant-rate baseline, complaint-type logistic regression and a model with additional request fields. The current multiseason experiment trains on March and September 2024 and uses March and September 2025 for development validation.

`save_nyc311_model.py` packages the selected classifier with its input contract and checksum. `predict_nyc311.py` loads and verifies it, while `nyc311_api.py` exposes `/health`, `/ready` and `/predict`. Docker contains the API code and dependencies; the saved model is mounted locally rather than bundled into the image.

High overall validation scores prompted a closer look at reliability. The seasonal and complaint-type diagnostics identified substantial overprediction for high-risk Elevator requests. `decide_nyc311_model_action.py` consequently records an **INVESTIGATE** decision without automatically changing the model.

There is also a separate manual update experiment using `collect_nyc311_updates.py`, `reconcile_nyc311_updates.py` and `plan_nyc311_update_window.py`. It tests revision history, replay and checkpoint rules. Overlapping windows reduce some missed-update risk, but they cannot guarantee complete change capture from a mutable API.

## Olist: from historical orders to ranking evidence

The Olist work begins with local orders, customers and order-item CSVs. Audits check the source and joins before generating one record per eligible order. An order is labelled late when its actual customer delivery **calendar date** is after the estimated date. Orders that were never delivered are outside this target; they are not automatically treated as on time.

The development comparison uses five chronological validation months. Training outcomes must have been observed before each validation period, and the reference setup includes a 45-day gap. Models start with purchase timing and customer location, then examine the extra signal in the promised delivery date and cart fields. Those additional fields are plausible checkout inputs, but their historical values have not been independently verified as immutable.

`train_olist_mlflow_v2.py` fits the chosen comparisons inside MLflow runs. `evaluate_olist_alert_budgets.py` asks a more practical ranking question: how many late deliveries appear in the highest-risk 5% or 10% of eligible orders? The promise-based model improves this retrospective ranking, while adding cart fields makes only a small further difference.

A separate calibration experiment made probability estimates worse. The maturity audit found that many eventual late deliveries had not finished by the historical calibration cutoff, making the calibration sample unrepresentative. The current decision is to keep Olist as a **research ranking study**. Its local lookup API reproduces historical scores for eligible delivered orders; it is not a checkout-time inference service.

## Shared code, tests and reproducibility

NYC 311 and Olist share three small utilities. `ml_common/integrity.py` checks file hashes, `ml_common/metrics.py` calculates binary classification scores, and `ml_common/classification.py` checks feature dimensions, training labels, class order and probability outputs around a caller-supplied classifier. Each study still defines its own eligibility, features, validation folds, estimator and decision rules.

The classifier helper preserves the existing categorical pipelines and unrounded probabilities. It is used in NYC training and Olist MLflow training. The NASA regression implementation and its archived verification source files remain unchanged.

The read-only `scripts/check_shared_classification.py` replay compares direct and shared classifier execution on the original, checksum-verified historical sources. Run it in the original experiment environment. It checks individual probability equality within that runtime, archived metrics to six-decimal tolerance, and the relevant alert counts. It does not write new model or tracking files.

The `tests/` directory covers data and feature contracts, synthetic evaluation examples, model input validation, API behaviour and update reconciliation. GitHub Actions runs the unit tests, synthetic Docker inference and recovery, disposable MLflow integration checks, isolated NASA tests, and frontend logic and browser tests. The separate `scripts/smoke_nyc311_docker.ps1` script loads a trusted local model and checks a real prediction.

Finally, `portfolio_evidence_walkthrough.py` reads previously generated aggregate JSON reports and writes a checked summary of the original NYC and Olist studies. It does not train new models or score new data. See the [walkthrough instructions](portfolio_evidence_walkthrough.md), [detailed technical reference](technical_reference.md) and [repository overview](../README.md).

## Where the evidence stops

NYC's historical dataset contains completed cases, and the original values of some published request fields are not independently verified at creation time. Olist's archive has a similar feature-history problem and excludes non-delivered orders from the current outcome. In addition, NYC September 2026 and Olist June–August 2018 were inspected in earlier experiments and cannot be presented as untouched final test periods.

Those limitations explain why the two projects end with different engineering decisions, even though both have reproducible development results.
