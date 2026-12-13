# Reproducing the two-case-study portfolio evidence walkthrough

This walkthrough brings together **existing, local aggregate reports** into one
validated receipt. It does **not** retrain, download data, interact with MLflow,
run the NYC API, score any new observations, or certify either model for production.

## What is actually demonstrated

| | NYC 311 | Olist |
| --- | --- | --- |
| Research question | On retrospectively completed complaints, classify closure beyond an illustrative 72 hours | Rank retrospectively delivered orders by likelihood of exceeding the promised calendar date |
| Model evidence | 2024 fit; March/September 2025 development validation, subgroup reliability and decision gates | Five expanding-window development folds with fixed top-5% and top-10% alert budgets |
| Engineering evidence | Verified collections/checksums, saved development model, local FastAPI/Docker smoke, tested monitoring rules | Fold-specific evaluation, maturity audit, actual-fit MLflow experiments |
| Decision | Investigate high-risk Elevator overconfidence; do not automatically retrain or deploy | Promise-only provisional ranking candidate; do not deploy a probability model |
| Unresolved | Mutable complaint category/borough/channel values, completed-case selection, as-of event history | Checkout field history, all-order outcomes and unknown archive cutoff |

The script checks status, common NYC dataset fingerprint, non-deployment decisions,
fixed Olist validation months, and alert-budget counts. It extracts a compact JSON
summary from *prior evaluations* rather than presenting new empirical evidence.

## Windows PowerShell example

From the repository root on branch `feature/predictive-systems-v2`:

```powershell
git pull --ff-only origin feature/predictive-systems-v2
python -m unittest discover -s tests -v

python portfolio_evidence_walkthrough.py `
  --nyc-seasonal local_data/nyc311_seasonal_reliability.json `
  --nyc-conditional local_data/nyc311_conditional_calibration.json `
  --nyc-robustness local_data/nyc311_calibration_robustness.json `
  --nyc-decision local_data/nyc311_monitoring_decision.json `
  --olist local_data/olist_alert_budget_evaluation.json `
  --output local_data/portfolio_evidence_walkthrough.json
```

Use the actual local Olist report filename if yours differs, e.g.
`local_data/olist_alert_budget_report.json`. The output must not already exist;
the script refuses overwrites. **Do not regenerate MLflow runs or raw datasets
to complete this walkthrough.**

The local output contains `APPLIED_ML_SYSTEMS_DEVELOPMENT_WALKTHROUGH` and
`reproduced_from_existing_reports_only=true`. Nothing is automatically
committed or uploaded; raw data and local reports are excluded from Git.

## Evidence boundaries and presentation

Read [NYC 311 monitoring decision](nyc311_monitoring_decision_record.md),
[Olist model-readiness review](olist_model_readiness_gate.md), and
[prediction-time and outcome-maturity gates](prediction_time_and_maturity_gates.md).

The September 2026 NYC cohort and June–August 2018 Olist cohort were already
examined. Neither may be advertised as an independent untouched test set.
NYC's local API demonstrates integration with a saved model, not a
prospectively validated all-incoming-request service. Olist has no deployed
inference endpoint. A reproducible development report and green CI do not
resolve unknown historical data provenance, selection bias or model calibration.

The next high-value effort is documenting these two tracks clearly in the
repository landing page, verifying the local walkthrough once, and choosing
only model improvements supported by new trustworthy evidence.
