# NASA C-MAPSS remaining-life prediction

I used C-MAPSS to work on a regression problem involving repeated sensor measurements. The aim is to estimate how many operating cycles remain at the time of a prediction. The engines are simulated. The model is intended for research and a local inference demonstration.

## Data and method

The [NASA archive](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) contains four training and test subsets. Attribution goes to A. Saxena and K. Goebel, NASA Ames Prognostics Data Repository (2008).

| Subset | Training engines | Fitting engines | Calibration engines | Test engines |
| --- | ---: | ---: | ---: | ---: |
| FD001 | 100 | 80 | 20 | 100 |
| FD002 | 260 | 208 | 52 | 259 |
| FD003 | 100 | 80 | 20 | 100 |
| FD004 | 249 | 199 | 50 | 248 |

The first fold of shuffled five-fold splitting (seed 42) defines calibration engines, with the remaining four folds used for fitting. Training windows end every ten cycles from cycle 20 and exclude the failure cycle. The target is the failure cycle minus the current cycle. Engine histories are kept separate.

For each subset I use the current age and the last 20 cycles of sensor readings. The three operating settings are available in the input. The first setting, rounded to an integer, defines the groups used to centre sensors using the first 20 readings of fitting engines only. The resulting 43 features consist of age, 21 adjusted sensor means and 21 linear trends.

Earlier development experiments compared age-only estimates, ridge regression, random forests, extra trees, boosting and a temporal convolutional network. I retained histogram gradient boosting with absolute-error loss and two independently fitted quantile models at 0.10 and 0.90. Each uses 75 iterations, 12 maximum leaves, a minimum of 15 samples per leaf and seed 42, with early stopping disabled.

The age baseline uses empirical 10th, 50th and 90th percentiles of remaining lives among fitting engines that survive beyond the current age. Calibration uses the engine-weighted 80th percentile of the interval miss score to widen both bounds. The calibration engines have no role in fitting sensor centres or estimators. This empirical procedure does not guarantee coverage at a new prediction endpoint.

## First official endpoint evaluation

The protocol, engine splits, model configuration and prediction file were frozen before opening the official answer files. Each of the 707 official test engines contributes one prediction at its last available cycle. The primary result gives equal weight to the four subsets.

| Subset | Age baseline MAE | Model MAE | Raw coverage | Calibrated coverage |
| --- | ---: | ---: | ---: | ---: |
| FD001 | 28.91 | 14.67 | 72.0% | 90.0% |
| FD002 | 30.81 | 18.07 | 78.4% | 84.6% |
| FD003 | 33.26 | 18.76 | 72.0% | 73.0% |
| FD004 | 44.59 | 23.10 | 71.0% | 89.9% |
| Equal-subset MAE | 34.39 | 18.65 | | |

The model reduced equal-subset MAE by 45.8%. The difference was -15.74 cycles, with a paired 95% bootstrap interval from -17.94 to -13.54 based on 10,000 resamples within the subsets. This interval describes test-engine variability conditional on the fitted models. It does not include variability from refitting or changes in operating conditions.

Mean subset RMSE fell from 41.81 to 26.64 cycles. The mean proportion of engines overestimated by more than 20 cycles fell from 41.7% to 23.0%. Large optimistic errors remain common.

The pooled calibrated range covered 85.6% of the endpoints against 74.0% before widening. It was wider on average, from 68.91 to 81.13 cycles, and its interval score increased from 93.18 to 94.52 (lower is better). FD003 achieved only 73% coverage, with 24 of 100 actual outcomes below the lower bound. Nine point estimates across all subsets lay outside their own calibrated intervals. Two short FD004 histories used the age baseline.

I retained the frozen model and its results. The official labels have now been examined. Any further tuning using these endpoints would be exploratory. These results cannot establish real-world maintenance safety, failure-warning timing or operational savings.

## Reproduce the benchmark

Keep the original archive in a local directory. The expected SHA-256 is

```text
74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f
```

The reference runtime was Linux x86-64, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, Joblib 1.5.3 and threadpoolctl 3.6.0. This benchmark has its own environment because the NYC model uses a different scikit-learn version.

From the repository root in PowerShell, build the separate dependency image. The base tag is mutable. The prediction and score checks below are required to establish whether a rebuild reproduces the reference results.

```powershell
Get-Content -Raw Dockerfile.nasa | docker build --platform linux/amd64 -t nasa-rul-development:local -
$image = "nasa-rul-development:local"
$repo = (Get-Location).Path
$data = "$HOME\Downloads\CMAPSSData.zip"
$dockerArgs = @(
    "--rm", "--platform", "linux/amd64", "--network", "none",
    "--env", "OMP_NUM_THREADS=1", "--env", "OPENBLAS_NUM_THREADS=1",
    "--env", "MKL_NUM_THREADS=1",
    "--mount", "type=bind,source=$repo,target=/app,readonly",
    "--mount", "type=bind,source=$data,target=/data/CMAPSSData.zip,readonly",
    "--workdir", "/app"
)
docker run @dockerArgs $image python -B nasa_benchmark.py /data/CMAPSSData.zip
```

The benchmark checks prediction bytes before accessing official answer files. Expect `NASA_BENCHMARK_PASS` and the prediction SHA-256

```text
634516799535acd487250c32d629f27d7e95a4a794a39fc9c27a35b74fa8243f
```

The original replay image and the integrated benchmark were verified on Linux and Windows Docker. No raw source files or trained binaries are included in Git.

## Save and use a model

Create a fresh local model directory. Existing model directories are preserved, so choose a different version name for a new training attempt.

```powershell
$out = Join-Path $repo "local_data\nasa_models"
New-Item -ItemType Directory -Force $out | Out-Null
docker run @dockerArgs --mount "type=bind,source=$out,target=/out" $image `
    python -B nasa_model.py train /data/CMAPSSData.zip /out/v1
```

Keep the metadata checksum printed by this trusted training run separately from the model directory. Supply that digest to verification and inference. A checksum provides integrity when compared with a trusted expected value. Joblib deserialization can execute code, so only use model artifacts from a trusted source.

```powershell
$pin = Read-Host "Enter the metadata SHA-256 from the trusted training output"
docker run @dockerArgs --mount "type=bind,source=$out,target=/out" $image `
    python -B nasa_model.py verify /out/v1 /data/CMAPSSData.zip `
    --metadata-sha256 $pin --receipt /out/verification-v1.json
```

The verifier uses only test trajectories. It must reproduce the prediction checksum without refitting or reading test answer files. It creates the receipt exclusively and will not overwrite an existing receipt. The saved bundles require the same runtime as the training metadata. Keep the original image available or reproduce its runtime before loading a bundle.

For local inference, use the `infer` command with a subset name and a whitespace-delimited history file. The file must begin with engine 1 and cycle 1, with contiguous engine and cycle identifiers, three operating settings and 21 finite sensor values per row. Multiple consecutive engines are supported. This example assumes a local history file in the model parent directory.

```powershell
docker run @dockerArgs --mount "type=bind,source=$out,target=/out,readonly" $image `
    python -B nasa_model.py infer /out/v1 FD001 /out/history.txt --metadata-sha256 $pin
```

Output includes the age baseline, model point prediction, raw and widened intervals, and flags for histories shorter than 20 cycles, age outside fitting support and point estimates outside the interval. The short-history fallback uses the age median. Outside fitting support the age baseline is zero by the frozen protocol, and the regression estimate is flagged as extrapolation. These flags expose limitations of the historical benchmark. None of the values is a validated maintenance recommendation.

## Uncertainty audit and experiment tracking

The original `NASA_endpoint_v1.zip` is a separate local study artifact containing the frozen protocol, explicit split, archived predictions and first evaluation report. Its expected SHA-256 is `3e9ec233f26561e5936ffda33c49feae5e64109c7c44961eb9f1906bf9f7175c`. It is required for the archived uncertainty audit and MLflow import and is not distributed with the repository. The benchmark replay above requires only the NASA source archive.

```powershell
$endpoint = "$HOME\Downloads\NASA_endpoint_v1.zip"
docker run @dockerArgs --mount "type=bind,source=$endpoint,target=/data/NASA_endpoint_v1.zip,readonly" $image `
    python -B nasa_uncertainty.py /data/CMAPSSData.zip /data/NASA_endpoint_v1.zip
```

The MLflow import runs in a separate experiment environment with `requirements-experiments.txt` installed. The tracking code verifies the archived scores, metadata, model bytes and receipt without deserializing the model. It logs aggregate metrics and evidence checksums. No model binaries, raw datasets or individual predictions are logged.

Run the following commands in that environment using the unchanged verifier source files from the receipt-producing checkout.

```powershell
$tracking = Join-Path $repo "local_data\nasa_tracking_v1"
$bundle = Join-Path $out "v1"
$verification = Join-Path $out "verification-v1.json"
python -B nasa_tracking.py record "$tracking" "$bundle" "$endpoint" "$verification" --metadata-sha256 $pin
python -B nasa_tracking.py verify "$tracking" "$bundle" "$endpoint" "$verification" --metadata-sha256 $pin
```

The import creates a dedicated local SQLite tracking store. It refuses to reuse an existing directory, including one left by a failed import. Preserve incomplete stores for investigation. Verification compares the finished run, metrics, parameters and evidence artifact with the local source evidence. The verification receipt describes a trusted local replay and is not a signed attestation of the original training process.

## Tests and current position

Synthetic tests exercise data validation, leakage prevention, numerical failure handling, artifact verification and tracking integrity. The full repository regression suite runs without downloading NASA data. Actual dataset and model reproduction are separate local checks.

The engineering workflow reproduces the frozen simulation study and makes its limitations visible. Further progress on reliability would require independent simulation or field evidence, particularly for FD003 and early engine ages.
