# Olist calibration: negative result and next diagnostic

**Status:** Retrospective development finding; do not deploy the calibrated models. This record preserves the results of `local_data/olist_temporal_calibration.json` without altering the original reports or MLflow runs.

The sigmoid-calibration study used five fixed future validation months. For each month, a base model was trained using older, already-delivered orders. A sigmoid calibrator was then fitted to orders purchased in the immediately preceding month **only if their deliveries had completed before validation began**. Calibration and validation observations were separate, but the calibration sample had a major selection problem.

| Validation month | Matured calibration orders | Late deliveries | Late share | Validation late share |
| --- | ---: | ---: | ---: | ---: |
| Sep 2017 | 2,850 | 15 | 0.53% | 4.39% |
| Nov 2017 | 2,939 | 20 | 0.68% | 12.40% |
| Jan 2018 | 3,332 | 18 | 0.54% | 5.70% |
| Mar 2018 | 3,080 | 14 | 0.45% | 18.96% |
| May 2018 | 4,224 | 49 | 1.16% | 6.56% |

The late rates above reflect *different purchase cohorts*. Their difference is not an estimate of bias by itself. Nevertheless, the selection rule structurally favours quickly delivered orders and underrepresents outcomes that take longer to mature.

**Five-fold mean, combined cart + promise logistic:** matched base ROC-AUC 0.653521, AP 0.167511, Brier 0.088691, ten-bin ECE 0.067075; sigmoid-calibrated ROC-AUC 0.653521, AP 0.167511, Brier 0.094607, ECE 0.089347. Mean top-10% recall remained 0.225971. The separately trained original 45-day reference had ROC-AUC 0.664530 and Brier 0.087893. Reference and inner-base models are **not** matched training cohorts.

**Five-fold mean, original location logistic:** matched base ROC-AUC 0.600719, AP 0.144641, Brier 0.089127; calibrated ROC-AUC 0.504253, AP 0.109600, Brier 0.094884. Ranking was reversed in January and March 2018: ROC-AUC 0.618094→0.381906 and 0.623073→0.376927. A negative fitted calibration slope could produce this; the source report did not log slope values, so this remains a hypothesis.

**Decision:** Preserve the negative result and original development baselines. Do not run another calibrator on the same selectively matured prior-month cohort. First quantify eventual outcomes and actual maturity by cutoff across *all purchase orders*, distinguish the source's retrospective final status from point-in-time status, and report both eventual delivered-only and all-order denominators. The archive does not establish its export cutoff. These audits do not solve right-censoring or prove purchase-time feature immutability.

Related scripts: `evaluate_olist_temporal_calibration.py` and `audit_olist_calibration_maturity.py`.
