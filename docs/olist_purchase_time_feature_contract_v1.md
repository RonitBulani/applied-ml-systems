# Olist purchase-time feature contract — v1

**Review date:** 2026-12-11  
**Status:** Proposed contract for retrospective research, **not production certification**  
**Companion:** [Methodology review v1](olist_methodology_review_v1.md)

## Prediction event and outcome

**Decision event:** When an order is placed (the recorded `order_purchase_timestamp`).  
**Study population:** Orders whose retrospective `order_status` is `delivered` and whose purchase time, actual customer delivery time and estimated delivery time pass `audit_olist.py::classify_delivery`.

**Label:** `late = int(order_delivered_customer_date.date() > order_estimated_delivery_date.date())`.

- Same estimated and actual **calendar date** counts as on time, even if delivery clock time is later.
- Delivery status and actual delivery date are outcome/eligibility fields **only**, never prediction features.
- The label describes completed deliveries, **not all incoming purchases**. We must not relabel undelivered cases as on-time or late without a separate target and censoring policy.
- The dataset is a historical retrospective extract; its source snapshot timestamp is not established.

## Evidence levels

- **Observed at decision event:** Event directly supplies the field at purchase (e.g. purchase timestamp). Presence in a retrospective export is still not evidence that mutable attributes were unchanged.
- **Provisional purchase-time proxy:** Plausibly known at purchase, but the archive lacks an as-of snapshot or field creation/change history.
- **Diagnostic only:** Useful for retrospective auditing but not approved for training.
- **Excluded:** Known or potentially post-purchase outcomes/fields that must not enter a purchase-time model.

## Current and candidate inputs

| Feature | Source fields / derivation | Research status | Availability evidence and next requirement |
| --- | --- | --- | --- |
| Purchase month, weekday, hour | `olist_orders_dataset.order_purchase_timestamp` | **Event-derived, include** | Order event timestamp is the stated decision time. Parsed as naive local timestamp; timezone is not specified in these files. |
| Customer state | `olist_customers_dataset.customer_state`, customer join by `customer_id` | **Provisional, currently included** | Original location as of the purchase not independently verified. |
| Item count | Count of `olist_order_items_dataset` rows per `order_id` | **Provisional, explored** | Confirm item entries represent the completed checkout cart and were not changed after order placement. |
| Total item price | Sum `price` over an order's item rows | **Provisional, explored** | Confirm price recorded was the charge agreed at checkout; currently uses retrospective values. |
| Freight total | Sum `freight_value` over an order's item rows | **Provisional, explored** | Confirm the freight charge was final and known at checkout. |
| Seller count | Count distinct `seller_id` over an order's item rows | **Provisional, explored** | Seller assignment at checkout needs provenance; multiple-seller orders exist. |
| Seller state | `olist_sellers_dataset.seller_state`, via item `seller_id` | **Provisional, not modelled** | Confirm historical seller-state and seller assignment at purchase; aggregate multi-seller orders consistently. |
| Product category | `olist_products_dataset.product_category_name` joined by `product_id` | **Provisional, not modelled** | Catalog as-of timing unknown; categories missing for 610 product records. |
| Product dimensions/weight | Product weight/length/height/width joined by `product_id` | **Provisional, not modelled** | Historical catalog values unknown; missing physical attributes for two products per field in raw audit. |
| Estimated delivery date | `olist_orders_dataset.order_estimated_delivery_date` | **Documented checkout-time meaning; diagnostic only for v1** | Published data dictionary says this estimate was communicated at purchase; retrospective immutability remains unverified. |
| Promised delivery days | `(estimated.date() - purchase.date()).days` | **Candidate for a separate, explicitly provisional study; not used in v1 models** | Checkout-time meaning supported by the published data dictionary; source-system value history absent. The 0–7-day band appears only in the examined later cohort. |
| Shipping limit | `olist_order_items_dataset.shipping_limit_date` | **Excluded** | No proof of availability at checkout; may be a later operational deadline. |
| Approval timestamp | `olist_orders_dataset.order_approved_at` | **Excluded** | Approval can follow purchase. |
| Carrier handoff, customer delivery timestamp | `order_delivered_carrier_date`, `order_delivered_customer_date` | **Excluded** | Post-purchase logistics observations; delivery timestamp only for labels. |
| Reviews | `olist_order_reviews_dataset` | **Excluded** | Post-purchase information. |
| Final order status | `olist_orders_dataset.order_status` | **Excluded** | Retrospective status used only for cohort construction. |
| Payments | `olist_order_payments_dataset` | **Not assessed; exclude for now** | Timing of payment confirmation and final aggregates not verified. |
| Geolocation | `olist_geolocation_dataset` | **Not assessed; exclude for now** | Multiple records per postal prefix; join semantics and as-of availability need audit. |

## Join and schema invariants

1. **One row per order** throughout the model dataset. Every item-level aggregate is grouped by `order_id` before joining the order-level label.
2. Source keys are checked for duplicate/missing order and customer IDs. A missing item/seller/product association is a data-quality event, not an invitation to silently multiply rows or drop labelled orders.
3. All preprocessing with learned parameters—imputation, category encoders, scaling—must fit on the **training portion of each historical fold only**.
4. Validation and test timestamps, labels and status must never be used as predictive inputs or to derive learned features.
5. Missingness handling and categorical unknown-value policy must be explicit in any saved model's feature contract.
6. Future inference must validate the field names, types, order and numerical constraints expected by the saved pipeline.
7. No raw order or customer records are committed to Git or logged as MLflow artifacts.

## Evaluation contract

- Preserve the original v1 baseline, ablation, nonlinear comparison, JSON reports and MLflow runs unchanged.
- Continue to use **five prespecified development validation months** for methodology and feature experiments: 2017-09, 2017-11, 2018-01, 2018-03, 2018-05.
- Keep training outcomes known before each simulated validation cutoff. Compare alternative fixed purchase gaps **only as documented sensitivity analysis**, not by choosing whichever performs best on one month.
- The previous June–August 2018 test period **has already been scored and inspected**; it is not a fresh holdout.
- Report fold-specific sample sizes, label prevalence, AP, ROC-AUC, Brier, plus calibrated risk and fixed alert-budget summaries when implemented.
- Do not claim prospective performance from retrospective completed-delivery validation.

## Open evidence questions and acceptance gates

1. **Delivery promise provenance:** The published Olist dataset dictionary describes `order_estimated_delivery_date` as the estimated date communicated at purchase, supporting a checkout-time interpretation. No change history proves that the retrospective value was never updated. Retain it as diagnostic-only in v1; any new experiment using it must explicitly disclose this remaining uncertainty. See [Olist data dictionary](https://github.com/aduverger/olist/blob/master/data/README.md).
2. **Final cart provenance:** Are price, freight, item quantities and seller assignments immutable after checkout? Without evidence, retain the *retrospective proxy* designation.
3. **Outcome coverage:** Is the original archive export/observation cutoff documented? It is not established by the CSVs inspected so far.
4. **Operational availability:** Can a real purchase-time request supply every required field? If not, restrict the use case or redesign the prediction event.
5. **Model readiness:** Require evaluation, calibration, drift, missingness and valid-input checks before advertising any order-late inference endpoint as reliable.

**Evidence update (2026-12-11):** The public field description supports the delivery promise being a checkout-time concept, but does not verify immutability in the archived CSV. The Olist estimated-promise audit is a separate read-only diagnostic, not model selection.\n\n**Current decision:** Keep the purchase-time/location logistic regression as the more conservative *development* baseline and the expanded cart model as an *exploratory* candidate. Do not save or deploy an Olist production model based on this contract alone.
