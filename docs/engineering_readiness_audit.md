# Portfolio and engineering readiness audit (12 December 2026)

This is a repository implementation audit, not a new model validation or a claim of production readiness.

## Verified from source

- **NYC 311:** Local FastAPI and Docker inference code exists. Model artifacts are loaded from a trusted local directory and are not committed or bundled into the Docker image. Checksums, feature order and a development-model metadata status are validated before loading. API behaviour is tested with mocked models; CI builds the image and checks health and expected *unavailable* readiness without a model.
- **Olist:** Retrospective delivered-only order analysis has chronological folds, outcome-maturity rules, sensitivity checks and versioned evaluation documentation. `train_olist_mlflow_v2.py` fits models within MLflow runs; the prior retrospective-import experiment is separate. There is no saved Olist inference artifact or API, and probability calibration is not accepted.
- **Shared code:** `ml_common/integrity.py` is used by both training workflows; `ml_common/metrics.py` is used by NYC's metrics function and Olist's development `evaluate` function. The report schemas, threshold policies, data loaders and splitting rules intentionally remain separate. Existing schema regression tests cover representative values.
- **Dependencies:** `requirements-api.txt` pins the serving artifact's scikit-learn version to 1.7.2. `requirements-ci.txt` adds test-client HTTP dependencies. **MLflow is not installed by these files**; Olist's tracked training additionally requires an explicit local MLflow installation. The local Olist reports and tracking database are excluded from Git.
- **Documentation:** The README describes both cases, limitations and local commands; detailed Olist methods/feature-provenance/negative calibration reports are under `docs/`. The README must not claim all-order, fully point-in-time or untouched-final-test validation for either study.

## Verified local integration evidence (12 December 2026)

The project owner ran `powershell -NoProfile -ExecutionPolicy Bypass -File .\\scripts\\smoke_nyc311_docker.ps1` on Windows. The provided terminal transcript confirms a Docker image build, successful `GET /health`, `GET /ready`, and real `POST /predict` using the existing trusted, read-only-mounted NYC 311 model. The script returned `NYC311_DOCKER_REAL_MODEL_SMOKE_PASS`.

- Model SHA-256: `ecf88c26a442a1f288201dd6a993744da0077dd44bbbee11b480a32ed2871630`.
- Example request predicted probability of a closure taking over 72 hours: **0.474432**, above the **0.40** development threshold.
- The smoke command runs against loopback port **18080** and cleans up its temporary container.
- This is **user-provided local integration evidence**, not an independent reproduction in GitHub CI. The smoke test does not establish prospective or all-incoming-request model reliability.

## Attribution and recruiter-facing summary update

The [data-source provenance note](data_sources_and_provenance.md) now links to the official NYC Open Data record and Olist's original Kaggle listing. It documents source caveats and explicitly **does not assert a verified Olist licence**. The README has been revised to show both case studies and the reusable components immediately, with clear limitations.

An optional `requirements-experiments.txt` separates experiment packages from the pinned NYC inference environment. **On 12 December 2026, the project owner's Windows environment was confirmed as Python 3.14.0, NumPy 2.3.3, scikit-learn 1.7.2 and MLflow 3.18.0. These are current local environment versions, not verified versions of the original historical training runs.** Record `python -m pip show mlflow scikit-learn numpy` before attempting an isolated reproduction. An unconstrained future install is not a deterministic recreation of the 2026 training environment.

## Limitations and ranked follow-up

1. **Reproducibility instructions** — document one supported way to install experiment dependencies, including MLflow, and check its compatibility with the existing local SQLite database. Do not automatically change/upgrade an established MLflow store to recreate earlier results.
2. **CI inference coverage** — local actual-model Docker smoke succeeded with a trusted mounted artifact. CI still checks health and unavailable readiness *without* a model; this local artifact-dependent integration is not reproduced in CI.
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
