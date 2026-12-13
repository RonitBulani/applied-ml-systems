# Portfolio evidence walkthrough

The two studies have different evaluation results and different levels of readiness. I added this script to bring their existing local reports into one checked summary, so it is easier to review the evidence together. It reads aggregate JSON files; it does not download data, fit or score models, call the API, or change MLflow records.

## What the reports cover

| | NYC 311 | Olist |
| --- | --- | --- |
| Research question | On retrospectively completed complaints, classify closure beyond an illustrative 72 hours | Rank retrospectively delivered orders by likelihood of exceeding the promised calendar date |
| Model evidence | 2024 fit; March/September 2025 development validation, subgroup reliability and decision gates | Five expanding-window development folds with fixed top-5% and top-10% alert budgets |
| Engineering evidence | Verified collections/checksums, saved development model, local FastAPI/Docker smoke, tested monitoring rules | Fold-specific evaluation, maturity audit, actual-fit MLflow experiments |
| Decision | Investigate high-risk Elevator overconfidence; do not automatically retrain or deploy | Promise-only provisional ranking candidate; do not deploy a probability model |
| Unresolved | Mutable complaint category/borough/channel values, completed-case selection, as-of event history | Checkout field history, all-order outcomes and unknown archive cutoff |

Before writing the summary, the script checks report types, the shared NYC data fingerprint, the recorded decisions, Olist's fixed validation months and alert-budget counts. Its output summarises work already completed; it is not a new evaluation.

## Windows PowerShell example

From the repository root on `main`:

```powershell
git pull --ff-only origin main
python -m unittest discover -s tests -v

python portfolio_evidence_walkthrough.py `
  --nyc-seasonal local_data/nyc311_seasonal_reliability.json `
  --nyc-conditional local_data/nyc311_conditional_calibration.json `
  --nyc-robustness local_data/nyc311_calibration_robustness.json `
  --nyc-decision local_data/nyc311_monitoring_decision.json `
  --olist local_data/olist_alert_budget_evaluation.json `
  --output local_data/portfolio_evidence_walkthrough.json
```

If your Olist report uses another filename, change the `--olist` argument accordingly. Choose an unused output path: the script does not overwrite an existing report. There is no need to rerun training or MLflow experiments.

A successful output contains `APPLIED_ML_SYSTEMS_DEVELOPMENT_WALKTHROUGH` and `reproduced_from_existing_reports_only=true`. The JSON stays local; no raw data or results are committed automatically.

## How to interpret the receipt

Read [NYC 311 monitoring decision](nyc311_monitoring_decision_record.md),
[Olist model-readiness review](olist_model_readiness_gate.md), and
[prediction-time and outcome-maturity gates](prediction_time_and_maturity_gates.md).

The NYC September 2026 and Olist June–August 2018 periods were examined in earlier experiments, so they are not untouched test sets. NYC's Docker demo confirms that the saved model can handle a local prediction request, but it does not establish performance on every incoming request. Olist has no inference service. The receipt makes the development evidence easier to inspect; it cannot resolve historical feature availability, outcome selection or calibration issues.
