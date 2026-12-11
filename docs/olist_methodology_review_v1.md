# Olist methodology review — v1

**Project:** Applied ML Systems  
**Review date:** 2026-12-11  
**Status:** Review and proposed changes; **no historical results have been altered**  
**Scope:** Olist late-delivery study, using code on the repository's `main` branch and the reports produced during the existing Olist workflow. Review is not a fresh audit of raw CSV rows.

## 1. Objective and evidence preservation

The existing Olist work is an exploratory, **retrospective completed-delivery** study. The operational question proposed was: *at the moment of purchase, is this order at risk of arriving after its promised delivery date?* The current data do not establish a fully verified purchase-time feature snapshot or outcomes for all orders that would have been open at prediction time.

Keep the original code, local JSON reports and MLflow runs as **v1 development evidence**. The MLflow experiment `olist-delivery-development` contains four successful *retrospective imports*, not MLflow-managed training. Do not overwrite those runs, relabel them as production results or present June–August 2018 as an untouched final holdout.

### Evidence inventory

| Evidence | Finding | Qualification |
| --- | --- | --- |
| `olist_initial_audit.json` | 99,441 orders; 96,470 eligible delivered orders; 6,534 late (6.7731%) | Delivered-only target; late means *actual calendar date* after *estimated calendar date*. |
| `olist_baseline_report.json` | Initial test ROC-AUC 0.483257, AP 0.042751, test prevalence 0.042844 | Test examined already; training and validation construction differs from rolling folds. |
| `olist_drift_report.json` | March 2018 late rate 18.96%; June 2018 1.16%; all 1,260 observed 0–7-day promises appear in the examined test cohort | Descriptive observations, not demonstrated causes of drift. Later-cohort censoring and estimate provenance need review. |
| `olist_feature_audit.json` | All 96,470 eligible delivered orders have items; 1,275 have multiple sellers; 610 products lack category | Join integrity does not prove feature availability at purchase. |
| `olist_expanding_windows_report.json` | Five development validation months, purchase gap 45 days; original logistic mean ROC-AUC 0.617777 | Expanding training windows overlap; fold outcomes and prevalences vary. |
| `olist_ablation_report.json` | All four cart features: mean ROC-AUC 0.629812, AP 0.151406; baseline logistic mean ROC-AUC 0.617777 | Exploratory cart snapshots only; aggregate means are unweighted across folds. |
| `olist_nonlinear_comparison.json` | Fixed histogram gradient boosting mean ROC-AUC 0.581884, below expanded logistic 0.629812 | One fixed configuration; not a general claim about boosted trees. |
| MLflow `olist-delivery-development` | Four model comparison runs, successful retrospective imports | Not evidence of live training or serving. |

The source JSON reports remain the authoritative record for precise numeric results. This document does not change the reported performance or select a new model.

## 2. Findings by methodological layer

### 2.1 Target and population — **high priority**

Current code in `audit_olist.py::classify_delivery` includes orders marked `delivered` with usable purchase, actual-delivery and estimated-delivery dates. It assigns `late=1` only when `actual.date() > estimated.date()`. Same-day deliveries are on time, regardless of hour.

- **Strength:** A clear retrospective label, consistently applied.
- **Limitation:** Non-delivered, cancelled, unavailable, shipped or still-open orders are excluded, not treated as on time. In particular, late or ultimately undelivered orders may be missing from a period's outcome population. Rates cannot be generalised to all orders at purchase.
- **Time-window risk:** The archive may not contain completed outcomes for orders near its end. Very low late rates in some later months could partly reflect this kind of selection/censoring, but the current reports do **not** quantify it.
- **Action:** Audit creation month × final status, missing actual-delivery dates, estimated deadlines and delivery completion lags. State what the source's observation/export cutoff is if independently documented; otherwise label it unknown.
- **Decision:** Retain delivered-only label as **v1 outcome**. Do not silently recode undelivered orders as late or on time.

A possible separate analytical target is “delivery takes more than N calendar days”; do not compare its metrics to the existing late-vs-promise results as if the tasks were the same. A genuinely purchase-time target for *all* orders would require reliable as-of snapshots or a carefully specified censoring framework.

### 2.2 Prediction time and feature provenance — **high priority**

Our stated decision point is *at order purchase*. Source CSVs are retrospective exports, not timestamped history of attribute changes.

| Candidate information | v1 treatment | Proposed v2 decision gate |
| --- | --- | --- |
| Order purchase time | Included | Retain; audit timezone and boundary assumptions (timestamps are naive in code). |
| Customer state | Included | Retain provisionally; original state as of purchase is not independently verified. |
| Item count, total price, freight, unique seller count | Exploratory comparison | Require documentation of cart / checkout / seller assignment timing. If unverified, label as retrospective proxies, not live-available features. |
| Product dimensions, category, seller geography | Not yet modelled | Check catalog timing, missingness and order-level aggregation before using. |
| Estimated delivery date or promised days | Diagnostic only | Verify that the *same promise value* was shown at checkout and not subsequently recomputed. Without proof, do not approve it for the purchase-time model. |
| Approval, shipping limit, carrier handoff, actual delivery, reviews | Excluded | Keep out of purchase-time features. Actual delivery can be used for retrospective labels only. |
| Order status | Outcome eligibility only | Never use final status as purchase-time input. |

**Important distinction:** The model would be missing a potentially central input if the original checkout promise was genuinely known, but including a retrospectively overwritten estimate would risk leakage. Neither assumption is established by these reports.

### 2.3 Splitting and training-label maturity — **high priority**

`train_olist_baseline.py` used a 70/15/15 chronological split on eventually delivered orders. Its training set does **not** have an outcome-maturity cutoff matching the expanding-window procedure. The original final period has already been scored and must not be represented as independent or untouched after further development.

`evaluate_olist_windows.py::fold_indices` uses a stronger development evaluation: training purchase earlier than validation start minus 45 days **and** `delivered < validation_start`. It keeps validations in September/November 2017 and January/March/May 2018, excluding June–August 2018.

**Remaining questions:**
1. Which purchase-date gap is justified by operational retraining cadence versus merely conservative?
2. How many training samples are lost to the 45-day purchase gap even though their outcomes were already known?
3. Does delivered-only selection distort comparisons across historical purchase months?
4. Are calendar cutoffs and unknown timezone handled explicitly?

**Proposed controlled sensitivity test:** Prespecify 0-, 30- and 45-day purchase gaps, **always requiring outcome availability before the fold training cutoff**, and compare training counts plus development-only metrics. This is not a license to choose the gap giving the highest score. Maintain equal folds and target definition.

**Validation qualification:** For any historical validation month, the label is calculated later from the retrospective archive. This is standard retrospective evaluation but must be called out, especially when outcomes beyond the archive's coverage may be missing.

### 2.4 Temporal drift and interpretation — **high priority**

Observed late rates and promise windows change sharply. The report alone cannot attribute changes to logistics performance, seasonality, platform policy, or a data extraction artifact. Before feature tuning:

- Plot monthly cohort size, final statuses, elapsed purchase-to-delivery days, estimated promise days, and the fraction with missing delivery outcomes.
- Investigate the **0–7-day promise band appearing only in the examined late period**. Check whether an estimate-date convention, cutoff effect or marketplace policy changed; describe as unresolved unless evidence is found.
- Examine whether differences reflect geographic/order mix versus changing within-group late rates, using development months for model-design decisions.
- Avoid overinterpreting low-count early months (e.g. individual 2016 months).

**Specific reporting bug:** `diagnose_olist_drift.py` uses `summarize(cohort_state)` for state-by-cohort statistics, where the `share` denominator is the **total across all cohort-state entries**, not the relevant cohort's total. The counts and each group's late rate are calculated within the group, but the `share` field is not a within-cohort state share. The same denominator issue occurs in `promise_bands_by_cohort`: these band shares are of *all eligible orders*, not within each cohort. This must be corrected or explicitly relabelled before interpreting composition shifts. Keep the original report for reproducibility, and emit a v2 report to a new filename.

### 2.5 Join grain, imputation and preprocessing — **moderate priority**

The feature audit found 110,189 item rows for 96,470 eligible orders, including 1,275 orders with multiple sellers. `compare_olist_cart_features.py` aggregates items by `order_id`, correctly avoiding duplicate order labels. Keep that invariant in all feature builders and tests.

Logistic models use one-hot encoding and fold-specific scaling; the boosting model uses a fold-fitted ordinal encoder and fixed categorical configuration. All pre-processing must remain **inside** the training fold. Extend tests for order-item cardinality, missing or nonfinite values, unknown categories, duplicate keys and inference-time feature order. Do not derive empirical encodings from validation outcomes.

### 2.6 Metrics and operational use — **moderate priority**

Keep average precision, ROC-AUC and Brier score reported **by fold** and with each fold's late prevalence; do not evaluate models based only on an unweighted average. Add development-only calibration and alert-capacity metrics such as precision/recall at a fixed top-5% or top-10% alert budget.

Current mean development values are descriptive and not guarantees of performance. A previous test ROC-AUC of 0.483 for the earlier baseline is evidence of limited transportability, not proof that the later cart model would or would not perform better on that period. Do not tune to that test period or rescore it as an untouched final holdout.

### 2.7 Experiment tracking and reproducibility — **moderate priority**

MLflow's four Olist runs are historical **imports** of JSON comparison outputs, each labelled `origin=retrospective_import`. They are not model artifacts or MLflow-managed model-fitting runs. The UI's empty Dataset field is consistent with not registering formal datasets.

Suggested next work:
- Preserve imported run IDs and input JSON hashes.
- Make future **new** training scripts log their configuration, data checksums, feature contract, dates, fold-level metrics and environment versions directly in MLflow when the run executes.
- Prefer a clearly named `v2` experiment over overwriting or disguising the existing runs.
- Maintain no raw order/customer-level data in source control.

### 2.8 Repository design and documentation — **moderate priority**

NYC 311 has a functioning development API, Docker image and CI. Olist has audits and offline training/evaluation scripts, **not** a serving API or a saved production candidate. There is no shared general-purpose pipeline package yet.

The current `README.md` still describes Olist as “planned”. Update it after agreeing the review's scope, making separate project status explicit. The workflow title `NYC 311 tests and image build` is also stale because the unit tests now cover both studies, though Docker still builds NYC only.

Avoid major refactors until the Olist data-contract and label issues are defined. Build reusable functionality *from the two concrete workflows*, not by guessing a framework in advance.

## 3. Decision register

| ID | Decision | Status |
| --- | --- | --- |
| D01 | Freeze the v1 JSON outputs and existing MLflow runs | **Adopt now** |
| D02 | Keep calendar-date late-delivery label for v1 completed-delivery analysis | **Adopt now** |
| D03 | Do not advertise the current Olist classifier as reliable for all purchases | **Adopt now** |
| D04 | Preserve order-level grain and training-fold-only preprocessing | **Adopt now** |
| D05 | Treat cart attributes and promise duration as *unverified purchase-time* features | **Adopt now** |
| D06 | Audit outcome censoring and label availability by purchase month | **Next validation** |
| D07 | Fix cohort-share denominators in a new diagnostic-report version | **Next code correction** |
| D08 | Investigate 0–7-day promise anomaly; check historical promise provenance | **Open research question** |
| D09 | Compare prespecified maturity-gap policies on development folds | **After D06** |
| D10 | Compare candidate features / alert-budget metrics only after D06–D09 | **Deferred** |
| D11 | Implement shared components and Olist serving once input contract is defensible | **Deferred** |

## 4. Ordered implementation plan

**Checkpoint A — outcome coverage and maturity audit (first coding change).** Build a read-only report for *all statuses*, indexed by purchase month: order count; final statuses; missing actual-delivery timestamps; observed delivery lags; proportion whose estimated deadline lies past a documented archive cutoff (if known). Include tests proving denominators and date-boundary handling. Do not presume a cutoff date.

**Checkpoint B — correct cohort share accounting.** Publish `olist_drift_report_v2.json` with within-cohort shares and clear denominators. Compare to v1; keep v1 unchanged.

**Checkpoint C — purchase-time feature contract.** Record each feature's origin, event time (if supported), transformations, null handling and whether provenance is proven, provisional or excluded. Specifically investigate the estimated delivery promise.

**Checkpoint D — sensitivity and usefulness.** With the fixed development folds, compare 0/30/45-day purchase gaps with outcome-maturity gates, and add calibration and predeclared alert-budget metrics. Report by fold and alongside previous values; do not re-use examined test outcomes for selection.

**Checkpoint E — reproducible MLflow-managed experiments and status documentation.** Capture new actual training runs in a new v2 experiment, update the README to reflect Olist's offline-workflow status, and only then extract shared components.

## 5. Explicit non-claims

This review does **not** establish why lateness changed over time; that estimates were available at checkout; that the Olist model is ready for deployment; that June–August 2018 is an untouched holdout; or that more complex models could never outperform logistic regression.

**Next action:** implement **Checkpoint A** with tests, run it against the existing local Olist archive and review the outcome-coverage report before changing models.
