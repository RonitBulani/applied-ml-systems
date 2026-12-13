# Prediction-time validity and label-maturity gates

**Status:** Code-and-source-contract audit, not external source-history certification. Neither case study is approved for operational deployment. These findings protect the Applied ML Systems portfolio from overstating retrospective performance.

## Distinguish three evidence questions

1. **No explicit leakage in the model matrix:** Does our code exclude the target and known post-event fields?
2. **Actual availability at decision time:** Were the recorded feature *values* already known and unchanged when inference would occur?
3. **Valid evaluable population:** Had the outcome matured, and did selection into the labelled dataset distort which events were included?

Passing question 1 **does not** establish 2 or 3. A static code audit cannot reconstruct changes absent from the source snapshots.

## NYC 311 — request-creation decision

Relevant code: `collect_nyc311.py`, `build_nyc311_training.py`, `train_nyc311_baseline.py`, `train_nyc311_multiseason.py`.

| Feature or field | Use | Evidence status |
| --- | --- | --- |
| Hour, weekday, month | Derive from `created_date` | Event-derived; direct code consistency check |
| `complaint_type` | Model predictor | Recorded in retrospective extract; original category and any recoding history unverified |
| `borough` | Model predictor | Retrospective field; original value at creation not independently verified |
| `open_data_channel_type` → `channel` | Model predictor | Retrospective field; value at creation not independently verified |
| `agency` | Collected but not in selected model | Do not add without assessing assignment/change timing |
| `closed_date`, `status` | Eligibility and over-72h target | Outcome/final state; excluded from model feature vector |
| `unique_key` | Collector deduplication | Not a model predictor |

**Population:** The training builder deliberately drops requests not `closed` at extraction or lacking a valid closure time. Its target is a retrospective completed-case property, **not** the risk for all new incoming complaints. Open requests disproportionately include long-running cases when data are cut off; the bias is not resolved by chronological train/validation splits.

**What code can establish:** The feature matrix excludes status, closed date and request ID; derived calendar parts match the creation timestamp; the model is trained on 2024 development records and validated in 2025. Existing September 2026 was previously examined, so no fresh-test claim.

**What remains unproven:** Historical complaint-type/borough/channel values as of creation, complete in-flight request population, point-in-time label-maturity rule, time-zone semantics and later uncontaminated evaluation. A 48-hour ingestion overlap does not provide historical source snapshots from years ago.

**Gate:** Keep current FastAPI/Docker inference a *local demonstration*, not a vetted all-request operational classifier. Before deployment-level claims, obtain record snapshots captured at or near request creation and track all incoming requests through a known outcome horizon; evaluate subgroup calibration and the completeness of 72-hour outcomes. Do not attempt to repair this with extra algorithms first.

## Olist — order-placement decision

Relevant code: `audit_olist.py`, `evaluate_olist_windows.py`, `compare_olist_promise_features.py`, `audit_olist_calibration_maturity.py`.

| Feature or field | Use | Evidence status |
| --- | --- | --- |
| Purchase month, weekday, hour | Model predictors | Derived from purchase event timestamp; no timezone metadata |
| `customer_state` | Conservative baseline | Plausibly at checkout; archived state history not verified |
| Promised delivery days / `order_estimated_delivery_date` | Leading experimental candidate | Published field meaning supports a checkout promise, but recorded historical value immutability not proven |
| Item count, price, freight and seller count | Combined experimental candidate | Aggregated by order; at-checkout historical values not proven |
| `order_status`, `order_delivered_customer_date` | Eligibility and target | Excluded from predictors; final retrospective values only |
| Approval, carrier handoff, reviews | Excluded | Known potentially after order placement |

**Population:** Model labels are defined only for retrospectively eventually delivered orders with valid timestamps, not all purchased orders. Non-delivery cannot simply be recoded as on time or late. The historical archive export cutoff is unknown.

**Existing maturity guard:** `evaluate_olist_windows.fold_indices` requires training purchases to precede the validation start by 45 days **and** each training delivery to be known strictly before validation starts. This is a valuable training safeguard, but it neither defines all-order outcomes nor proves validation labels were fully observable in the original archive. The documented prior-month sigmoid calibration failure demonstrates severe early-completion selection.

**Gate:** Retain the promise-only candidate as research-oriented **ranking** evidence and the conservative model as reference; do not promote precise probabilities, calibrators or an operational order API. An operational assessment needs preserved checkout-time snapshots, source extraction cutoff, status/censoring policy for all purchased orders, and a genuinely independent later cohort. June–August 2018 has already been examined, not a fresh holdout.

## Cross-project engineering milestone

The repository already has working data audits, chronological validation, development metrics, NYC local API and Docker smoke tests, and Olist actual-fit MLflow tracking. Build on those instead of proliferating new experiments.

**Decision:** Feature exclusion is partially verified by existing code, while historical feature values and populations remain unverified. This is a *documentation and evidence gate*, not a failed software unit test or a claim that the models are worthless. Tests may enforce that no known outcome fields enter model feature lists and that Olist historical training excludes unavailable future delivery outcomes, but tests cannot certify missing event histories.

**Next practical step:** Add narrow regression checks around current predictor lists and maturity boundaries; then incorporate this readiness distinction into the case-study navigation and produce one reproducible demonstration that shows the two case studies' different maturity levels.

No raw data, model artifacts or new evaluation metrics are committed with this record.
