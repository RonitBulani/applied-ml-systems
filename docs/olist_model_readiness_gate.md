# Olist: what the ranking results support

This document records why I kept Olist as a retrospective late-delivery ranking study. The review uses existing development results; it does not describe a new training run or an operational approval.

## Decision

The results are useful for comparing which historical delivered orders would have ranked highest for attention. I retained the **promise-based model as a provisional research candidate**, rather than developing an operational checkout API or applying another calibration method to the same data.

The practical question behind the study is which 5% or 10% of orders might deserve extra attention at checkout. That would only make sense if the information used by the model existed at checkout, the outcome could be established for all relevant orders, and some useful action could follow an alert. The historical archive cannot verify all three conditions.

## Existing development evidence

- Among 99,441 archival orders, 96,470 are retrospectively eligible delivered orders; 6,534 arrived after the promised delivery calendar date. Non-delivered and incomplete outcomes are excluded, not classified as on time.
- The best reported *exploratory* cart + promise logistic achieved mean five-fold ROC-AUC 0.664530, AP approximately 0.1719, Brier 0.087893, ECE approximately 0.06344.
- At a fixed top-10% alert capacity, the combined experimental model reported mean precision 21.11% and recall 23.60%; the location-and-time logistic reported 15.63% precision and 16.99% recall. These are unweighted development-fold means, not a final holdout or live utility estimate.
- The five fixed development months are September and November 2017, January, March and May 2018. All fit cohorts require delivery outcome available before the corresponding validation start and observe the 45-day reference purchase gap.
- June–August 2018 was already scored in earlier work; it must not be repurposed as an untouched holdout.
- A separated sigmoid calibration experiment **worsened** mean Brier/ECE. Of 1,952 eventual late deliveries in the relevant preceding-month purchase cohorts, only 116 had matured by their calibration cutoff, showing severe outcome-dependent availability in that calibration design. Do not refit a calibrator on that same biased sample.

See [technical case study](olist_case_study.md), [feature availability contract](olist_purchase_time_feature_contract_v1.md), and [calibration negative result](olist_temporal_calibration_negative_result.md).

## Three questions before moving further

### 1. Would an alert be useful?

Use the already implemented `evaluate_olist_alert_budgets.py` evidence before running more fits:

1. Report **per-month** top-5% and top-10% precision, recall, lift, and captured late cases, not only their unweighted mean.
2. Compare the exploratory combined model with purchase-time/location logistic and the constant-rate baseline; constant-prior tied rankings are *not* a meaningful targeting policy. For an honest operational comparison, an explicit chronological or random-allocation rule would need independent justification.
3. Define an illustrative break-even equation for investigation: expected benefit from a true useful alert versus review costs and unsuccessful-alert costs. Do not invent savings, available interventions, SLA promises, or supplier actions.
4. Assess month-to-month instability: an attractive average that fails badly in one fold is a risk, not proof of viability.

**Pass:** A clear, reproducible use-case-specific ranking gain across development months, with assumptions and failures stated. **Not a pass:** A single high ROC-AUC, average fold metric, or arbitrarily tuned alert threshold.

### 2. Could the model use genuinely available checkout information?

The conservative feature set is purchase timestamp plus provisional customer state. Cart totals, seller assignment and archived promised date are plausible checkout fields but **not independently verified as unchanged from checkout**. The promised delivery date is described in source documentation as given to the customer at purchase, but that does not verify its immutable history in this archive.

The current target is late delivery *conditional on eventual delivery*. It does **not** define the fate of cancelled, still-open or ultimately undelivered orders at checkout. The archive export date is unknown. Establish a prospective all-purchase outcome/maturity policy or keep the task explicitly retrospective. Do not silently label non-delivery as on time/late.

**Pass:** A traceable decision-time feature contract and suitable as-of outcome evidence, or an explicit restriction to an offline retrospective research question. **Not a pass:** Treating final status and retrospective columns as a live snapshot.

### 3. Would the results hold on new data?

The five development folds have already informed feature choice and diagnostics. A recalibrator, boosted model or retraining candidate must be checked against a genuinely independent later cohort with mature outcomes and no prior use for selection. No such untouched cohort is established in the currently reviewed public Olist archive.

**Pass:** Later uncontaminated evaluation evidence, stable business utility and acceptable calibration if using probabilities to make decisions. **Not a pass:** Retuning against the same folds and describing the resulting increase as final performance.

## Engineering decision

I have not packaged an operational checkout API or automatic retraining service. The later [local prediction interface](frontend_setup.md) includes a historical lookup for eligible delivered orders only. It reproduces the original fold scores, not a prospective checkout prediction. The existing MLflow runs, data fingerprints and negative calibration result are more useful at this stage than another model trained on the same development folds. The next meaningful improvement would depend on stronger checkout-time data and independent evaluation.

The alert-budget results below have already been reviewed. They help answer the ranking question without fitting new models.


## What the alert-budget comparison showed

The local report `olist_alert_budget_evaluation.json` (source values from `evaluate_olist_alert_budgets.py`) provides *unweighted* five-fold mean metrics for a fixed **top-10%** review capacity:

| Model | Precision | Recall | Lift versus monthly late prevalence |
| --- | ---: | ---: | ---: |
| Purchase-time/location logistic | 0.156252 | 0.169907 | 1.698565 |
| + provisional checkout promise | 0.207768 | 0.230340 | 2.302732 |
| + provisional cart | 0.169547 | 0.186105 | 1.860499 |
| + provisional cart and promise | 0.211105 | 0.235992 | 2.359252 |

The combined model's additional recall versus promise-only is **0.005652** (0.565 percentage points); precision improves **0.003337** (0.334 percentage points). This small improvement does not justify approving more unverified features for operational use. The promise-only model improves top-10% recall over the conservative location model in **all five development folds**, but that observation is still development evidence, not an independent test.

**By-month top-10% precision (location / promise-only / cart+promise):**

| Development month | Eligible orders | Late cases | Location | Promise | Cart + promise |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2017-09 | 4,150 | 182 | 0.113253 | 0.137349 | 0.144578 |
| 2017-11 | 7,288 | 904 | 0.156379 | 0.182442 | 0.193416 |
| 2018-01 | 7,069 | 403 | 0.090523 | 0.107496 | 0.111740 |
| 2018-03 | 7,003 | 1,328 | 0.336662 | 0.430813 | 0.426534 |
| 2018-05 | 6,749 | 443 | 0.084444 | 0.180741 | 0.179259 |

These monthly percentages vary substantially partly because the late-delivery prevalence changes (4.39%, 12.40%, 5.70%, 18.96%, 6.56%). Compare within-month lift and recall as well as precision; avoid portraying the mean as stable live performance. The constant-rate comparator has fully tied scores and therefore no meaningful risk ranking at a fixed capacity. Probability calibration remains inadequate for operational thresholds; the negative calibration result is preserved.

**Current conclusion:** The promise-only model offers most of the measured improvement over the other logistic variants with fewer unverified inputs, so it remains the simpler research candidate for ranking. A later comparison with a historical state and promise-band rule found mean top-10% precision improved by 2.039 percentage points, but the monthly stability criterion failed. See the [evidence-only reviewer](deployment_readiness.md). The cart-plus-promise variant is a useful comparison, not a production selection. Before any live use, I would need a clearer account of checkout-time fields, the full order population and new validation data.
