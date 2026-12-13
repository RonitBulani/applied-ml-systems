# NYC 311: development monitoring decision record

**Decision:** INVESTIGATE. **Scope:** 2025 development validation only; no automated retraining, recalibration, deployment, or new 2026 evaluation.

## Evidence and provenance

The evidence was produced locally using the same prepared dataset fingerprint:
`09974a5a7897c234a1ed764a8580453f52c9d08a7a5a78a488839e23ae28cba6`.

- `evaluate_nyc311_seasonal_reliability.py` fits the existing request-time model using March/September 2024 and evaluates March/September 2025 without changing its fixed 0.40 threshold. Validation ROC-AUC was 0.945659 (March) and 0.949552 (September); average precision was 0.812150 and 0.810054. ECE increased from 0.014215 to 0.018838. These are development estimates, not an untouched test.
- `diagnose_nyc311_conditional_calibration.py` found average predicted risk exceeded observed delayed-closure frequency by 0.009685 in March and 0.018285 in September, a net increase of 0.008600 (0.86 percentage points).
- `review_nyc311_calibration_robustness.py` shows that the total signed-bias change survives regrouping, but its decomposition depends on grouping choices:

| Minimum category size per season | Complaint types retained | Complaint-mix contribution | Within-category contribution |
|---|---:|---:|---:|
| 300 | 39 | +0.000882 | +0.007717 |
| 500 | 27 | +0.001356 | +0.007243 |
| 1000 | 12 | -0.002834 | +0.011434 |

The decomposition applies to *signed mean prediction bias*, **not** to ECE. Category composition and within-category change are not causal mechanisms inferred by this calculation.

## Specific subgroup alert

The predeclared illustrative monitoring rule flags a subgroup with at least 100 high-risk cases when the mean predicted risk exceeds the **upper Wilson 95% bound** of the observed high-risk rate by at least 10 percentage points.

| Elevator, predicted risk >= 90% | March 2025 | September 2025 |
|---|---:|---:|
| High-risk request count | 450 | 375 |
| Mean predicted risk | 0.932663 | 0.955552 |
| Observed over-72h rate | 0.613333 | 0.496000 |
| Wilson 95% interval for observed rate | [0.567560, 0.657188] | [0.445693, 0.546388] |
| Predicted minus observed | +31.933 pp | +45.955 pp |
| Predicted minus upper Wilson bound | +27.548 pp | +40.916 pp |

Wilson intervals describe binomial observation uncertainty conditional on these selected cases, **not** model-fitting uncertainty, correlated temporal outcomes, or source-selection bias. The analysis reconstructs positive counts from rounded aggregate rates.

`decide_nyc311_model_action.py` returned **INVESTIGATE** with two `HIGH_RISK_OVERPREDICTION` triggers for Elevator. `automatic_retraining_authorised=false`; `deployment_or_promotion_authorised=false`. Its monitoring thresholds are illustrative policy, not calibrated to operational costs.

## Decision and next milestone

Do **not** retune a calibrator or threshold against the same 2025 development observations and label that an independent improvement. Preserve the finding, the unchanged model and the underlying local JSON reports. Because the September 2026 dataset was examined in an earlier experiment, it is not an untouched test.

For a credible model-change decision, first specify prediction-time features and label-maturity rules; obtain a genuinely fresh evaluation window and an appropriate comparator; measure subgroup reliability alongside overall ranking, calibration and operational utility. Retaining historical snapshots may be necessary to distinguish request-time attributes and maturity from retrospective final states.

For this portfolio, the present demonstration is an **evidence-gated monitoring decision**, not a production monitoring service. Further development should prioritise reproducible end-to-end demonstration and the separate Olist case study rather than proliferating calibration experiments.

## Reproduction (local data only)

```powershell
python evaluate_nyc311_seasonal_reliability.py --dataset-dir local_data/closed_cohort_multiseason --output local_data/nyc311_seasonal_reliability.json
python diagnose_nyc311_conditional_calibration.py --dataset-dir local_data/closed_cohort_multiseason --output local_data/nyc311_conditional_calibration.json
python review_nyc311_calibration_robustness.py --report local_data/nyc311_conditional_calibration.json --output local_data/nyc311_calibration_robustness.json
python decide_nyc311_model_action.py --seasonal local_data/nyc311_seasonal_reliability.json --conditional local_data/nyc311_conditional_calibration.json --robustness local_data/nyc311_calibration_robustness.json --output local_data/nyc311_monitoring_decision.json
```

Output paths must be unused; scripts refuse to overwrite reports. Raw records and generated JSON reports remain in `local_data/`, outside Git.
