# Olist delivery-delay modelling — technical case study

## Objective and dataset

This retrospective case study asks whether we can rank **already delivered** Brazilian e-commerce orders by the risk that their actual delivery **calendar date** exceeded their estimated delivery calendar date.

Source: Olist Brazilian E-Commerce public CSVs. The archive contains **99,441 orders**, of which **96,470** satisfy the delivered-and-valid-timestamp eligibility rule; **6,534** of those are late (6.77%). Another 2,963 have other retrospective statuses and eight delivered orders lack a usable actual delivery date.

The intended hypothetical prediction event is order purchase. **A retrospective completed-delivery outcome is not a prospectively observed all-order target.** This study does not predict cancellation or non-delivery and must not be described as validated on all incoming purchases.

## Preparation and feature contract

Orders and customers are joined at order level. Order-item rows are **aggregated by order ID before joining**, to avoid duplicate order labels or artificial sample inflation in multi-item/multi-seller orders. Calendar purchase features are month, weekday and hour; customer state is an unverified historical purchase-time proxy. Experimental cart features are item count, summed item price, summed freight and distinct seller count; they use `log1p` and their archived as-of-purchase values are not independently verified.

The public Olist field description says the estimated delivery date is communicated at purchase, supporting its checkout-time meaning. **The archived field's immutability is still not independently proven**, so promised calendar days remains a provisional experimental input. No actual delivery date, final order status, customer reviews, or post-purchase logistics timestamp enters the feature matrix.

See [feature contract](olist_purchase_time_feature_contract_v1.md) for the evidence levels and exclusions.

## Chronological development

Five fixed development validation months: **2017-09, 2017-11, 2018-01, 2018-03, 2018-05**. Expanding training cohorts include only purchases before validation start minus a **45-day reference gap**, with actual delivery known **before validation begins**. Learned encoding and scaling are fitted separately in each fold.

The June–August 2018 period was evaluated in an earlier baseline experiment and **is not an untouched holdout**; later experiments exclude it from selection. All figures below are retrospective development fold means, not independent final-test or operational estimates.

| Fixed model | Mean ROC-AUC | Mean average precision | Mean Brier |
| --- | ---: | ---: | ---: |
| Constant rate | 0.5000 | 0.0960 | 0.089215 |
| Location + purchase time | 0.6178 | 0.1492 | 0.088964 |
| Location + time + cart | 0.6298 | 0.1514 | 0.088708 |
| Location + time + promise | 0.6468 | 0.1657 | 0.087969 |
| Location + time + cart + promise | **0.6645** | **0.1719** | **0.087893** |

The combined provisional logistic model has mean **top-10%-risk precision 21.11%** and **top-10%-risk recall 23.60%**, compared with **15.63% precision** and **16.99% recall** for the original location/time logistic. It still misses most eventual late deliveries when only 10% of orders can be flagged. Ranking gains do not certify probability reliability.

## Sensitivity, diagnostics and negative results

- A read-only audit of delivery promises showed a pronounced shift towards shorter promised intervals in July and August 2018 in *all source orders*, not just completed-delivery selection. No policy change or causal mechanism was established.
- With independent outcome-maturity requirements, 0-, 30- and 45-day purchase-gap policies produced similar combined model ROC-AUC (~0.665–0.669). The arbitrary 45-day gap excluded about 6,303 already-matured training examples on average; the study kept 45 days as reference rather than picking the best observed gap.
- The combined model's mean **10-bin ECE is 0.06344** and mean Brier is 0.087893. Fold-level mean risk often disagrees sharply with observed late rates, especially March 2018. Brier and bin-based ECE measure different properties; neither by itself licenses operational probabilities.
- A temporally separated sigmoid calibration trial **made probability quality worse**: for the matched combined model Brier increased from 0.088691 to 0.094607 and ECE from 0.067075 to 0.089347. The original location/time model even experienced risk-order inversion in two folds.
- The maturity audit identified the mechanism: across the five preceding-month calibration cohorts, **27,537** eventually delivered orders were eligible, but only **16,425** had been delivered by their historical cutoff. Of **1,952** eventual late deliveries, only **116** were in the matured sample (5.94%); the other **1,836** were not yet delivered. Fitting calibration only on fast-completed orders severely underrepresented lateness. Later outcomes are known only retrospectively and are not legitimate historical training labels.
- No alternative calibrator was promoted after this failure. See [calibration negative result](olist_temporal_calibration_negative_result.md).

## Reproducible experiment tracking

`train_olist_mlflow_v2.py` actually fits the three development model variants within MLflow runs in **`olist-delivery-v2-actual-training`**, logging historical fold metrics, summary metrics, software versions, checksums of the source orders/customers/items CSVs, a configuration fingerprint and aggregate-only evidence artifacts. The earlier `olist-delivery-development` experiment was a **retrospective import**; it is preserved separately.

The local dataset, SQLite MLflow tracking database and JSON reports are excluded from Git. The v2 workflow refuses duplicate source/configuration fingerprints and does not log training rows or packaged model binaries. The receipt from the completed run records mean ROC-AUC **0.617777** (original), **0.646830** (promise) and **0.664530** (combined), matching the earlier development comparison.

Reproduce locally after obtaining the public Olist source CSVs and placing them in `local_data/olist_raw`:

```powershell
python -m unittest discover -s tests -v
python train_olist_mlflow_v2.py --data-dir .\local_data\olist_raw --tracking-db .\local_data\mlflow.db --receipt .\local_data\olist_v2_mlflow_training_receipt.json
```

The MLflow database must already exist; an existing same-fingerprint run or receipt is intentionally rejected. **Do not rerun simply to reproduce an already logged run.**

## Scope and next steps

This is a **retrospective ML experiment and reproducible training workflow**, not an order-delay API or production-ready classifier. Unresolved requirements include purchase-time feature provenance, a documented archive extraction timestamp, a complete point-in-time all-order outcome policy, calibration that does not suffer from selectively matured labels, and evaluation on genuinely new data.

The next software milestone is reusable components that genuinely apply to **both** NYC 311 and Olist; dataset-specific selection, target construction, temporal validation and feature availability policies must remain separate.
