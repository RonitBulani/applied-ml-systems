# NYC 311: why I kept the model unchanged

**Decision: INVESTIGATE.** The 2025 development results showed a reliability problem in one complaint category. I kept the model and its evaluation results unchanged rather than recalibrating against the same observations. This is a development monitoring decision, not approval to deploy the model.

## What prompted the review

All three analyses use the same prepared dataset, identified by SHA-256 fingerprint:
`09974a5a7897c234a1ed764a8580453f52c9d08a7a5a78a488839e23ae28cba6`.

- `evaluate_nyc311_seasonal_reliability.py` fits the existing request-time model using March/September 2024 and evaluates March/September 2025 without changing its fixed 0.40 threshold. Validation ROC-AUC was 0.945659 (March) and 0.949552 (September); average precision was 0.812150 and 0.810054. ECE increased from 0.014215 to 0.018838. These are development estimates, not an untouched test.
- `diagnose_nyc311_conditional_calibration.py` found average predicted risk exceeded observed delayed-closure frequency by 0.009685 in March and 0.018285 in September, a net increase of 0.008600 (0.86 percentage points).
- `review_nyc311_calibration_robustness.py` shows that the total signed-bias change survives regrouping, but its decomposition depends on grouping choices:

| Minimum category size per season | Complaint types retained | Complaint-mix contribution | Within-category contribution |
|---|---:|---:|---:|
| 300 | 39 | +0.000882 | +0.007717 |
| 500 | 27 | +0.001356 | +0.007243 |
| 1000 | 12 | -0.002834 | +0.011434 |

This separates changes in the mix of complaint types from changes within those types. It describes *signed average prediction bias*, not ECE, and it does not establish why the changes happened.

## The Elevator finding

I used a fixed illustrative monitoring rule: a subgroup must contain at least 100 high-risk requests, and its average predicted risk must exceed the **upper Wilson 95% bound** of the observed rate by at least 10 percentage points. Elevator requests met this rule in both development periods.

| Elevator, predicted risk >= 90% | March 2025 | September 2025 |
|---|---:|---:|
| High-risk request count | 450 | 375 |
| Mean predicted risk | 0.932663 | 0.955552 |
| Observed over-72h rate | 0.613333 | 0.496000 |
| Wilson 95% interval for observed rate | [0.567560, 0.657188] | [0.445693, 0.546388] |
| Predicted minus observed | +31.933 pp | +45.955 pp |
| Predicted minus upper Wilson bound | +27.548 pp | +40.916 pp |

The Wilson intervals describe uncertainty in the observed rate for these selected cases. They do not cover uncertainty in model fitting, dependence between observations or selection bias. Positive counts were reconstructed from rounded aggregate rates.

`decide_nyc311_model_action.py` returned **INVESTIGATE** with two `HIGH_RISK_OVERPREDICTION` triggers for Elevator. `automatic_retraining_authorised=false`; `deployment_or_promotion_authorised=false`. Its monitoring thresholds are illustrative policy, not calibrated to operational costs.

## Why I did not retrain

Changing the threshold or calibrator using the same 2025 observations might improve those particular scores without showing that the change generalises. I therefore retained the original model and local results. September 2026 was examined in an earlier experiment, so it cannot serve as an untouched test period either.

Before changing the model, I would first establish which features were genuinely available at request creation and how outcomes mature. A fresh validation period could then compare the existing and proposed models on overall ranking, calibration, subgroup reliability and practical usefulness. Historical snapshots may be needed to separate request-time values from later updates.

For now, the monitoring script records and explains an investigation decision. It does not operate as a live monitoring service or trigger automated retraining.

## Reproduction (local data only)

```powershell
python evaluate_nyc311_seasonal_reliability.py --dataset-dir local_data/closed_cohort_multiseason --output local_data/nyc311_seasonal_reliability.json
python diagnose_nyc311_conditional_calibration.py --dataset-dir local_data/closed_cohort_multiseason --output local_data/nyc311_conditional_calibration.json
python review_nyc311_calibration_robustness.py --report local_data/nyc311_conditional_calibration.json --output local_data/nyc311_calibration_robustness.json
python decide_nyc311_model_action.py --seasonal local_data/nyc311_seasonal_reliability.json --conditional local_data/nyc311_conditional_calibration.json --robustness local_data/nyc311_calibration_robustness.json --output local_data/nyc311_monitoring_decision.json
```

Output paths must be unused; scripts refuse to overwrite reports. Raw records and generated JSON reports remain in `local_data/`, outside Git.
