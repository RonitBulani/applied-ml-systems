# Applied ML Systems

I built three machine-learning case studies to work through the steps between collecting data and deciding whether a model is useful. They cover different problems, but all involve the same questions: can I trust the data, does the model perform consistently over time, and what would need to change before using it in practice?

- **NYC 311** looks at whether completed service requests took more than 72 hours to close. It includes a saved classifier and a working local prediction API.
- **Olist** looks at late deliveries in historical e-commerce orders. It focuses on ranking orders for review, tracking experiments and checking whether the available data could support a real checkout-time decision.
- **NASA C-MAPSS** estimates remaining operating cycles for simulated turbofan engines. It includes engine-level evaluation, saved point and quantile regression models, and local inference.

All three studies include data checks, retrospective evaluation and tests. I also document results that were less encouraging.

## Review the results without datasets or models

The evidence-only frontend shows the methods, historical comparisons and limitations for all three datasets. It needs Node.js 22.12 or later, but no Python, Docker, saved models or source data. From a fresh clone:

```powershell
cd frontend
npm ci
npm run build:review
npm run preview:review
```

Open http://127.0.0.1:4173/. This view does not offer predictions. For the full local prediction demo, follow the next section.

## The three case studies

| | NYC 311 | Olist | NASA C-MAPSS |
| --- | --- | --- | --- |
| **Prediction task** | Closure taking more than 72 hours, among completed requests | Delivery after the estimated date, among eventually delivered orders | Remaining operating cycles for a simulated engine |
| **Development evaluation** | Trained on March/September 2024; validated on March/September 2025 | Five historical validation months from September 2017 to May 2018 | 707 official test endpoints across four simulation subsets (first evaluated December 2026) |
| **Key result** | ROC-AUC **0.948**; average precision **0.812** | Promise-based model: mean ROC-AUC **0.647**; **20.8%** precision when reviewing the highest-risk 10% | Equal-subset MAE **18.65 cycles**, versus **34.39** for the age-based baseline |
| **What I built** | API collection and checksums, training, saved model, FastAPI, Docker, calibration diagnostics | Data and feature audits, chronological comparisons, MLflow experiments, alert-budget evaluation | Engine-level splits, historical sensor features, boosted point and quantile models, verified local inference and MLflow evidence |
| **Current position** | Working local inference demo; investigate subgroup overconfidence | Retrospective ranking; monthly stability criterion failed | Reproduced simulation benchmark; interval reliability remains under review |

These are retrospective results. NASA initially used the official test engines as a held-out simulation benchmark. Those answers have now been examined, so further use is historical reproduction. The NYC study excludes open requests, while Olist covers orders that were eventually delivered. Neither dataset provides a complete, verified history of every feature as it stood at prediction time. The 72-hour NYC threshold is my analytical choice, not an official service-level agreement.

## What I found

### NYC 311: good overall scores can hide a reliability problem

The selected logistic regression model performed well on the 2025 development data. Complaint type accounted for most of its predictive strength, with borough, submission channel and creation-time fields providing a smaller improvement.

The calibration checks revealed a problem that the overall ROC-AUC did not show. Among Elevator requests assigned at least 90% risk, the model's mean prediction exceeded the observed rate of delayed closure by **31.9 percentage points** in March 2025 and **46.0 points** in September 2025.

Rather than automatically adjusting the model using those same observations, I kept the original results and added a monitoring decision that returns **INVESTIGATE**. The [monitoring decision record](docs/nyc311_monitoring_decision_record.md) explains the evidence and what further validation would be needed.

The saved model runs locally through FastAPI and Docker. It demonstrates the inference pipeline, but the completed-request training data would not justify using it to make decisions about every incoming service request.

### Olist: ranking improved, but calibration and data history remain open

The initial model used purchase timing and customer location. Adding the estimated delivery promise improved mean precision at a fixed top-10% review capacity from **15.6% to 20.8%** across five development folds. Adding provisional cart features raised it to **21.1%**, a relatively small further gain.

I kept the simpler promise-based version as the research candidate because the extra cart features offered little improvement and their checkout-time availability is not independently verified in the archive.

Against a stronger historical state and promise-band rule, the promise-based model improved mean top-10% precision by 2.039 percentage points, but the month-to-month stability criterion failed. The [evidence-only reviewer](docs/deployment_readiness.md) shows the comparison. This limits the case for further development on the same archive.

A separate sigmoid calibration experiment made the probability estimates worse. The maturity audit showed that many late deliveries had not yet completed by the historical calibration cutoff. That result is part of the case study, not something I have hidden or tuned away. See the [Olist readiness review](docs/olist_model_readiness_gate.md) and [calibration analysis](docs/olist_temporal_calibration_negative_result.md).

The local lookup API reproduces the historical scores. The archive is sufficient for this retrospective comparison, but not for claiming an operational checkout model.

### NASA C-MAPSS: predicting remaining life from sensor histories

I compared an age-based median remaining-life estimate with regression models using the most recent 20 cycles of sensor readings. Histogram gradient boosting with operating-condition-adjusted sensor means and trends gave the best point estimates among the tested methods.

On the first official endpoint evaluation, the model reduced equal-subset mean absolute error by 45.8%. All four subsets improved. The point model still overestimated remaining life by more than 20 cycles for 23.0% of engines on average across the subsets.

The intervals were less consistent. After calibration, FD003 achieved 73% coverage against the intended 80%. I retained the original predictions and documented the error. Further tuning requires separate evaluation data. The saved models independently reproduced all 707 predictions in Docker.

The [NASA case study and reproduction guide](docs/nasa_remaining_life.md) explains the methods, local inference and MLflow records. These experiments use simulated engines and do not establish a maintenance decision policy.

## How the repository is organised

The [architecture overview](docs/architecture_overview.md) follows the three datasets from collection and validation through to evaluation and the final decisions. NYC 311 and Olist share small checksum and probability-metric helpers in `ml_common/`; the models and their evaluation rules remain separate.

### Try the local prediction interface

The React frontend lets you choose a dataset and request an understandable prediction. Olist uses identifiers from the verified historical delivered-order archive. NASA uses a simulation subset, engine identifier and optional observed cycle. NYC uses the existing development API.

The model and data services run locally in their own environments. After preparing the images and dependencies, run `python -B scripts/run_local_demo.py` to start all three services and the frontend. The [frontend setup guide](docs/frontend_setup.md) describes the prerequisites, individual startup commands, evaluation views and limitations of the prediction results.

For a closer look:

- [Deployment readiness and reviewer setup](docs/deployment_readiness.md) — evidence-only build, clean-clone checks and the limits of public deployment.
- [Portfolio evidence walkthrough](docs/portfolio_evidence_walkthrough.md) — combines existing local evaluation reports without retraining.
- [Technical reference and full commands](docs/technical_reference.md) — data preparation, training, model saving, inference and Docker.
- [Local reproducibility guide](docs/local_reproducibility_and_docker_smoke.md) — environments and saved-model smoke test.
- [Data sources and provenance](docs/data_sources_and_provenance.md) — source attribution, licensing and the limits of the historical data.

### Run the tests

From the repository root:

```powershell
python -m pip install -r requirements-ci.txt
python -m unittest discover -s tests -v
```

GitHub Actions runs the regression suite, checks the NYC API with a temporary synthetic classifier, exercises the Olist and NASA MLflow workflows in disposable stores, and runs the NASA tests in their separate Docker environment. I tested the prediction endpoint separately using the saved NYC 311 model. For the Brooklyn street condition request in `example_request.json`, the model estimated a 47.44% probability of closure taking more than 72 hours. This exceeded the 40% threshold.

To repeat the check, start Docker Desktop, place your trusted model files in `local_data/nyc311_dev_model_v1` and [set `NYC311_METADATA_SHA256`](docs/nyc311_release_check.md) in the same PowerShell session.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\smoke_nyc311_docker.ps1
```

The repository excludes trained model binaries, raw datasets, local experiment reports and MLflow databases. The frontend includes curated aggregate evaluation values. The [evidence walkthrough](docs/portfolio_evidence_walkthrough.md) explains how to use the existing local JSON reports if you have them.

## Tools and data

**Python, pandas, NumPy, scikit-learn, FastAPI, Docker, SQLite, MLflow, React, Vite, Playwright and GitHub Actions.** Optional experiments use additional libraries; their dependencies are kept separate from the local API.

The original data comes from [NASA C-MAPSS](https://data.nasa.gov/docs/legacy/CMAPSSData.zip), [NYC Open Data](https://data.cityofnewyork.us/resource/erm2-nwe9.json) and the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). Olist's source listing uses **CC BY-NC-SA 4.0**; its data files are not redistributed here. See the [provenance notes](docs/data_sources_and_provenance.md) for details.

The September 2026 NYC data and June–August 2018 Olist data have already been examined in earlier experiments, so neither is an untouched final test set. A fresh evaluation period and better prediction-time records would be needed before moving either model towards live use.

## Current scope and next steps

The three case studies are complete within their retrospective research and local demonstration scope. The shared utilities, local launcher and evidence-only reviewer are retained for reproduction and learning. No additional fitting on the already examined evaluation periods is planned.

The separate NYC public-status observation pilot remains an investigation of data availability and outcome maturity, not a prospective evaluation of the historical classifier. It does not block completion of the local portfolio. New operational forecasting and automated model lifecycle work will be developed separately. Public live serving and production security certification are outside the scope of this repository.

The original source code is available under the [MIT licence](LICENSE). This does not change the rights or terms of any source datasets or third-party dependencies.
