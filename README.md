# Applied ML Systems

**Two end-to-end applied ML case studies — one locally served classifier, one retrospective business-risk ranking study.** This repository demonstrates data validation, chronological evaluation, experiment tracking, model reliability diagnostics, and evidence-based decisions about when **not** to deploy.

| | NYC 311 — closure delay | Olist — delivery lateness |
| --- | --- | --- |
| **Question** | For a retrospectively completed service request, did closure take over 72 hours? | For a retrospectively delivered order, did delivery occur after the promised calendar date? |
| **Approach** | Logistic regression and simpler baselines; 2024 training, 2025 development validation | Logistic regression variants; five chronological development validation months |
| **Selected evidence** | **ROC-AUC 0.948**, average precision **0.812** on 2025 development data | Promise-only research candidate: **ROC-AUC 0.647**, top-10% alert precision **20.8%** (five-fold unweighted means) |
| **Engineering** | Manifest/checksum-validated collection, saved model, local FastAPI + Docker, monitoring decision | Audited order-level features, maturity-aware folds, MLflow actual-fit experiments, fixed alert-budget evaluation |
| **Decision** | **INVESTIGATE** marked subgroup overconfidence; do not auto-retrain | Useful retrospective risk ranking; no deployment-ready probability model |

**Readiness matters:** Neither result is an independent prospective deployment evaluation. NYC's completed-case sample excludes still-open requests; Olist includes only eventually delivered orders. Historical feature values are not fully verifiable as available at prediction time. The 72-hour NYC threshold is **analytical, not an official SLA**. See [prediction-time and outcome-maturity gates](docs/prediction_time_and_maturity_gates.md).

## Architecture and reproducibility

The [architecture overview](docs/architecture_overview.md) explains the data-to-evidence paths, where the two studies share code, and why only NYC has a local inference service.

- **Start here:** [read-only portfolio evidence walkthrough](docs/portfolio_evidence_walkthrough.md), which combines existing local results into a validated decision receipt without retraining or rescore.
- **NYC reliability:** [monitoring decision record](docs/nyc311_monitoring_decision_record.md) — Elevator high-risk overprediction in March and September 2025 triggered **INVESTIGATE**, not an automatic model change.
- **Olist usefulness:** [model-readiness and alert-budget comparison](docs/olist_model_readiness_gate.md) — delivery-promise information accounts for most of the measured ranking improvement; cart features provide a small additional gain.
- **Full implementation instructions:** [technical reference](docs/technical_reference.md), [local reproducibility / Docker smoke guide](docs/local_reproducibility_and_docker_smoke.md), and [data provenance](docs/data_sources_and_provenance.md).

### Run the automated checks

From the project root with Python installed:

```powershell
python -m pip install -r requirements-ci.txt
python -m unittest discover -s tests -v
```

GitHub Actions runs the unit tests and builds the NYC API Docker image. A **separate local smoke script** checks actual model loading and `POST /predict` using a trusted saved model that is **not bundled with the repository**:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke_nyc311_docker.ps1
```

To replay the **aggregate-only** cross-project evidence walkthrough, use the [command sequence and local report requirements in the walkthrough guide](docs/portfolio_evidence_walkthrough.md). The repository intentionally excludes raw datasets, MLflow databases, generated reports and model binaries.

## What the evaluation uncovered

**NYC 311:** Overall ranking is strong, but complaint type drives most of the performance. Reliability is uneven: for Elevator cases scored at least 90% risk, mean predictions exceeded observed delayed-closure frequency by about **31.9** and **46.0 percentage points** in the two 2025 development periods. The evidence-gated monitoring script flagged this and refused automated retraining/deployment.

**Olist:** At the fixed top-10% review budget, the conservative time/location model achieved mean precision **15.6%**, versus **20.8%** with the provisional checkout promise. Adding provisional cart features increased it to **21.1%**, a small extra improvement. A separate sigmoid calibration attempt worsened scores; that negative result remains documented. The promise-based variant is a **research ranking candidate**, not an operational predictor.

The earlier NYC September 2026 and Olist June–August 2018 periods **have already been examined**, so they are not untouched test sets for new model selection.

## Tech stack

Python · pandas / NumPy · scikit-learn · FastAPI · Docker · MLflow · SQLite · GitHub Actions. Optional Olist experimental comparisons use additional libraries; the core Docker API remains separate from experiment-tracking dependencies. The `ml_common/` module currently shares only checksum and probability-metric helpers — this is **not** a unified multi-dataset ML framework.

## Data and usage

- [NYC Open Data: 311 service requests](https://data.cityofnewyork.us/resource/erm2-nwe9.json) — selected fields only; no names or exact addresses collected for these workflows.
- [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — source listing states **CC BY-NC-SA 4.0**; data files are not redistributed here.

See [source attribution and redistribution notes](docs/data_sources_and_provenance.md). No source-code licence has yet been chosen for this repository. **The existence of working development software does not imply permission to use the models for real service or customer decisions.**
