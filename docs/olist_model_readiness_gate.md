# Olist model-readiness gate: decision before further model development

**Status:** Methodology and evidence review; no model retrained, no new test scored, no operational approval.

## Decision

Retain **Olist as a retrospective, delivered-order risk-ranking research case study**. The next milestone is a *business-utility and feasibility gate*, not another calibration algorithm or an API.

The hypothetical operational decision is: **at checkout, which 5% or 10% of orders would merit additional attention because of a risk of delivery after the promised calendar date?** An alert is useful only if (1) the affected order is in a population for which the outcome can be meaningfully defined, (2) the alert-time features really exist, and (3) an intervention has some plausible benefit and cost. The public archive does not establish these conditions for live deployment.

## Existing development evidence

- Among 99,441 archival orders, 96,470 are retrospectively eligible delivered orders; 6,534 arrived after the promised delivery calendar date. Non-delivered and incomplete outcomes are excluded, not classified as on time.
- The best reported *exploratory* cart + promise logistic achieved mean five-fold ROC-AUC 0.664530, AP approximately 0.1719, Brier 0.087893, ECE approximately 0.06344.
- At a fixed top-10% alert capacity, the combined experimental model reported mean precision 21.11% and recall 23.60%; the location-and-time logistic reported 15.63% precision and 16.99% recall. These are unweighted development-fold means, not a final holdout or live utility estimate.
- The five fixed development months are September and November 2017, January, March and May 2018. All fit cohorts require delivery outcome available before the corresponding validation start and observe the 45-day reference purchase gap.
- June–August 2018 was already scored in earlier work; it must not be repurposed as an untouched holdout.
- A separated sigmoid calibration experiment **worsened** mean Brier/ECE. Of 1,952 eventual late deliveries in the relevant preceding-month purchase cohorts, only 116 had matured by their calibration cutoff, showing severe outcome-dependent availability in that calibration design. Do not refit a calibrator on that same biased sample.

See [technical case study](olist_case_study.md), [feature availability contract](olist_purchase_time_feature_contract_v1.md), and [calibration negative result](olist_temporal_calibration_negative_result.md).

## Three explicit gates

### Gate A — Operational usefulness (evaluate development evidence first)

Use the already implemented `evaluate_olist_alert_budgets.py` evidence before running more fits:

1. Report **per-month** top-5% and top-10% precision, recall, lift, and captured late cases, not only their unweighted mean.
2. Compare the exploratory combined model with purchase-time/location logistic and the constant-rate baseline; constant-prior tied rankings are *not* a meaningful targeting policy. For an honest operational comparison, an explicit chronological or random-allocation rule would need independent justification.
3. Define an illustrative break-even equation for investigation: expected benefit from a true useful alert versus review costs and unsuccessful-alert costs. Do not invent savings, available interventions, SLA promises, or supplier actions.
4. Assess month-to-month instability: an attractive average that fails badly in one fold is a risk, not proof of viability.

**Pass:** A clear, reproducible use-case-specific ranking gain across development months, with assumptions and failures stated. **Not a pass:** A single high ROC-AUC, average fold metric, or arbitrarily tuned alert threshold.

### Gate B — Prediction-time feasibility and outcome maturity

The conservative feature set is purchase timestamp plus provisional customer state. Cart totals, seller assignment and archived promised date are plausible checkout fields but **not independently verified as unchanged from checkout**. The promised delivery date is described in source documentation as given to the customer at purchase, but that does not verify its immutable history in this archive.

The current target is late delivery *conditional on eventual delivery*. It does **not** define the fate of cancelled, still-open or ultimately undelivered orders at checkout. The archive export date is unknown. Establish a prospective all-purchase outcome/maturity policy or keep the task explicitly retrospective. Do not silently label non-delivery as on time/late.

**Pass:** A traceable decision-time feature contract and suitable as-of outcome evidence, or an explicit restriction to an offline retrospective research question. **Not a pass:** Treating final status and retrospective columns as a live snapshot.

### Gate C — Independent generalisation before model changes

The five development folds have already informed feature choice and diagnostics. A recalibrator, boosted model or retraining candidate must be checked against a genuinely independent later cohort with mature outcomes and no prior use for selection. No such untouched cohort is established in the currently reviewed public Olist archive.

**Pass:** Later uncontaminated evaluation evidence, stable business utility and acceptable calibration if using probabilities to make decisions. **Not a pass:** Retuning against the same folds and describing the resulting increase as final performance.

## Portfolio engineering decision

Avoid building an Olist API or automated retraining service until Gate B is supported. Preserve the actual-fit MLflow history, data fingerprint and negative calibration result; don't rerun an existing fingerprint merely to add another experiment. For this repository, a clear *research-only ranking report with an explicit no-deploy decision* is preferable to a misleading production facade.

**Next concrete action:** Review the existing `olist_alert_budget_report.json` (if present locally) for monthly top-5% and top-10% performance across the constant, conservative and provisional models. That uses existing evidence and does not require more model fitting. If the report is unavailable, use the existing script once to generate it locally, to a new output path. Then decide whether ranking usefulness merits further feature work or whether the case study should be closed with an honest limitation.


## Alert-budget evidence reviewed (five development months)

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

**Model-readiness decision:** The exploratory promise-only model is the parsimonious research candidate for *ranking*, pending checkout-time provenance. Retain the combined model as an exploratory upper-reference. Do not save, deploy, recalibrate or select a production model from these already examined folds. Address outcome population, feature provenance and genuinely fresh validation first.
