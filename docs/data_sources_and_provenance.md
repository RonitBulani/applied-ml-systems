# Dataset sources, provenance and use constraints

## NYC 311

**Publisher:** City of New York, NYC Open Data.

**Dataset:** [311 Service Requests from 2020 to Present](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9/about_data), Socrata identifier `erm2-nwe9` (API: `https://data.cityofnewyork.us/resource/erm2-nwe9.json`).

**Collection procedure in this repository:** `collect_nyc311.py` requests specific service-request fields in bounded seven-day windows, saves paginated responses with a manifest and source checksums, and excludes exact addresses, names and coordinates. The existing multiseason study includes March/September 2024, March/September 2025, and September 2026.

**Important qualifications:** NYC Open Data is a changing operational source rather than an immutable historical feature store. Existing extracts are selected snapshots; we cannot independently prove all extracted fields match their values at original request creation. This project studies completed requests, not every incoming request. Do not present the development metrics as operational service reliability.

**Data rights:** Attribute the City of New York and follow the source portal's current usage terms before redistribution. Source data and derived record-level datasets are not committed here.

## Olist

**Publisher / dataset author:** Olist.

**Original source:** [Brazilian E-Commerce Public Dataset by Olist, Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

**Local source arrangement:** Place original source CSVs under `local_data/olist_raw`. The project joins orders to customers and aggregates order-item details to the order level. `train_olist_mlflow_v2.py` records SHA-256 fingerprints for the orders, customers and items CSVs. Dataset bytes and the local SQLite MLflow store are not committed to Git.

**Important qualifications:** The archive does not carry a verified extraction/snapshot timestamp in the project's evidence. Its final `order_status` field cannot reconstruct historical in-flight statuses at past prediction cutoffs. Cart fields and the purchase-time immutability of the estimated delivery promise remain provisional. The study's target applies only to eventually delivered orders, and a late-delivery label cannot be inferred for historical cancellations/undelivered orders. The formerly examined June–August 2018 outcomes are not an untouched final test.

**Data rights (source listing checked 2026-12-13):** The [original Olist Kaggle dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) currently lists **Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International (CC BY-NC-SA 4.0)**. Attribute Olist and link to the source and [licence terms](https://creativecommons.org/licenses/by-nc-sa/4.0/). Reuse of the *dataset* must respect the non-commercial and share-alike terms; this is not a licence granted to this repository's original source code. The exact downloaded dataset version and the downstream treatment of modified datasets have not been independently verified. Do not bundle raw CSVs with a public release; the absence of raw CSVs from Git is intentional.

## NASA C-MAPSS

**Source:** A. Saxena and K. Goebel, NASA Ames Prognostics Data Repository (2008). [Original C-MAPSS archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip).

The dataset contains simulated turbofan degradation trajectories. The exact archive used here has SHA-256 `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`. It contains 709 training engines and 707 official test engines across FD001–FD004. The count of 249 FD004 training engines follows the trajectory file itself.

The repository validates source bytes, separates fitting and calibration engines, and checks the original endpoint prediction checksum before scoring official answer files. The official endpoints have been examined. They must be treated as consumed test evidence.

Raw files, trained binaries and local tracking stores are excluded from Git. The MIT licence covers the original repository code. It does not establish redistribution rights for the source archive or study artifacts. The [NASA reproduction guide](nasa_remaining_life.md) describes the local inputs and evaluation scope.

## Reproduction record

The verified local Olist v2 receipt identifies three actual-fit MLflow runs and a source/configuration fingerprint. Its raw source checksums protect against accidental dataset substitution, but **do not by themselves prove the official dataset release version or historical immutability**. The local NYC Docker smoke test separately verified the saved development model and an end-to-end prediction.

For environment metadata without upgrading dependencies, record the output of:

```powershell
python --version
python -m pip show numpy scikit-learn mlflow
```

If the current environment's versions differ from those recorded during the experiment, do not silently describe it as an exact reproduction. Do not rerun or modify the existing MLflow database solely to establish versions.
