# Architecture overview — Applied ML Systems

This repository contains **two intentionally different applied-ML lifecycles**. They share a narrow layer of utilities but not a production platform.

## At a glance

```text
NYC 311 public API                           Olist historical CSVs (local)
        |                                               |
Bounded collection + checksum manifests        Raw-data and join audits
        |                                               |
Completed-case table / 72h label               Delivered-only late-date label
        |                                               |
2024 train / 2025 development validation       Five chronological development folds
        |                                               |
Logistic baseline comparison                   Logistic variant/feature comparison
        |                                               |
Saved development model                         Actual-fit MLflow experiments
        |                                               |
FastAPI + local Docker smoke                    Alert-budget ranking analysis
        |                                               |
Subgroup calibration diagnostics               Failed calibration/maturity audit
        |                                               |
Evidence-gated INVESTIGATE                     Research-only promise candidate
        |                                               |
        +------- Aggregate-only walkthrough ------------+
                     no new model fitting
```

## NYC 311 path

1. **Ingest:** `collect_nyc311.py` stores bounded, filtered 311 API pages with manifests and SHA-256 checksums. `audit_collected_nyc311.py` checks the collection. The source can change during pagination; this is not a transactional snapshot.
2. **Labels / features:** `build_nyc311_training.py` retains completed requests with valid closure timestamps and derives the 72-hour target. `train_nyc311_baseline.py` and `train_nyc311_multiseason.py` compare constant and logistic baselines with creation-time calendar fields, complaint type, borough and channel.
3. **Model artifact / local inference:** `save_nyc311_model.py` packages the chosen development model. `predict_nyc311.py` validates its checksum and inputs. `nyc311_api.py` provides local `/health`, `/ready` and `/predict`. `Dockerfile` packages code and dependencies **without embedding data or the saved model**.
4. **Reliability:** `evaluate_nyc311_seasonal_reliability.py`, `diagnose_nyc311_conditional_calibration.py` and `review_nyc311_calibration_robustness.py` examine the 2025 development periods. `decide_nyc311_model_action.py` emits an investigative decision, never an automatic retraining instruction.
5. **Optional manual probes:** `collect_nyc311_updates.py`, `reconcile_nyc311_updates.py` and `plan_nyc311_update_window.py` demonstrate bounded update reconciliation with explicit checkpoint safeguards. They **do not guarantee change-data capture** under a mutable source.

**Boundary:** This is a local integration demonstration trained on retrospective completed cases, not an all-incoming-request service. Published complaint type, borough and channel histories are not proven to be immutable at request creation.

## Olist path

1. **Inputs:** Local, uncommitted Olist orders, customers and item CSVs; `audit_olist.py` checks validity. Aggregations are order-level to avoid duplicated targets.
2. **Label:** Actual customer delivery *calendar date* later than the estimated date, among eventually delivered orders with valid timestamps. Non-delivered orders are excluded, not called on time.
3. **Chronological comparisons:** `evaluate_olist_windows.py` and `compare_olist_promise_features.py` use five development months and a historical training-maturity cutoff. Promise and cart inputs remain **provisional checkout proxies**.
4. **Tracking / decisions:** `train_olist_mlflow_v2.py` fits selected experiments inside MLflow runs; `evaluate_olist_alert_budgets.py` compares top-5% and top-10% targeting. `evaluate_olist_temporal_calibration.py` and maturity audits explain a negative recalibration result.
5. **Boundary:** Olist has **no packaged inference service or operationally calibrated risk model**. The analysis ranks retrospectively delivered orders only; an unknown source snapshot cutoff prevents an all-order operational claim.

## Shared pieces and validation

- `ml_common/integrity.py` — chunked file SHA-256 checksums.
- `ml_common/metrics.py` — probability evaluation helpers.
- `tests/` — synthetic fixtures, feature/label guards, mocked API and reconciliation tests.
- `.github/workflows/tests.yml` — unit tests and Docker build; CI's container check intentionally sees readiness unavailable **without** a mounted saved model.
- `scripts/smoke_nyc311_docker.ps1` — **separate** real-model local smoke check.
- `portfolio_evidence_walkthrough.py` — combines five existing aggregate reports into a checked JSON receipt, without accessing raw data, retraining, scoring test periods or changing MLflow.

## What to inspect next

For an interviewer, follow the [README](../README.md) → [portfolio walkthrough](portfolio_evidence_walkthrough.md) → [NYC reliability decision](nyc311_monitoring_decision_record.md) / [Olist model-readiness decision](olist_model_readiness_gate.md). Detailed scripts and commands remain in the [technical reference](technical_reference.md).

**Evaluation caveat:** NYC September 2026 and Olist June–August 2018 were examined in prior experiments, so neither is an untouched test set. All reported performance must be described as development evidence. Feature-time provenance and full-population label maturity remain open questions.
