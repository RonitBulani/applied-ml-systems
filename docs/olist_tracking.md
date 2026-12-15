# Checking Olist training records

I compared three logistic regression models across five validation months. The original MLflow runs listed all nine available columns for each model. The preprocessing pipelines selected four, five and nine respectively. I kept the original records and changed how new runs report their inputs.

| Model | Inputs before encoding |
|---|---|
| Purchase time and location | Customer state, purchase month, weekday and hour |
| Purchase time and promise | The four base columns plus promised calendar days |
| Cart and promise | The four base columns, item count, total price, total freight, seller count and promised calendar days |

The study covers historical delivered orders. The tracking checks cannot establish whether every cart or promise field was available in its recorded form at checkout.

## Run the synthetic check

From the repository root, use a separate environment with `requirements-experiments.txt` installed. The [local setup guide](local_reproducibility_and_docker_smoke.md) covers the environment and historical tracking database.

```powershell
$python = ".\.venv-experiments\Scripts\python.exe"
& $python -B -m unittest discover -s tests -q
& $python -I -B .\scripts\check_olist_tracking.py
```

The second command after setup generates 720 synthetic orders and uses a temporary SQLite database. It interrupts a batch, simulates a failed artifact write and starts a second trainer while the first holds the lock. It also checks missing receipts, altered evidence and duplicate or inactive runs. The lines beginning with `BLOCKED` show expected refusals. Look for `RECOVERY_TRIAL_PASS` followed by `TEMP_CLEANUP_PASS`.

## What a new run records

The training receipt links each model to its MLflow run ID and selected columns. Each run stores a `development_evidence.json` file with the input schema, fold results and summary metrics. The evidence digest covers the JSON content, so formatting changes alone do not affect it.

The configuration fingerprint still uses the original data manifest, input schema and training settings. Separate hashes describe the data manifest, training source files and selected runtime details. Changing the environment alone does not permit a duplicate run. The recorded Git state covers the listed training files. An unknown revision means Git information was unavailable. Package versions describe the environment but do not reproduce every dependency.

## Inspect an existing batch

Keep other writers idle. Use the expected configuration fingerprint from a trusted record. The following commands assume a local MLflow SQLite database and the default experiment. Replace the two placeholders before running them. The artifact root is the experiment directory containing the run ID folders.

```powershell
$batch = @(
    '--database', '.\local_data\mlflow.db',
    '--receipt', '.\local_data\olist_v2_mlflow_training_receipt.json',
    '--fingerprint', 'REPLACE_WITH_CONFIGURATION_SHA256'
)
$artifacts = 'REPLACE_WITH_LOCAL_EXPERIMENT_DIRECTORY'
& $python .\audit_olist_runs.py @batch
& $python .\verify_olist_evidence.py @batch --root $artifacts
```

The audit checks run identities and states. A matching receipt alone cannot establish that the metrics agree. The evidence check compares the three artifacts with the receipt, recorded parameters, provenance and 70 latest metric values per model. It recomputes fold means from stored scores. It does not regenerate predictions or detect coordinated edits to every copy.

Older records without evidence hashes return `UNVERIFIED_NO_EVIDENCE_DIGEST`. Preserve these records. If a run is missing, incomplete, inactive or duplicated, inspect its history before taking any further action. A missing tag alone cannot establish that training never started.

## Review a missing or malformed receipt

Use recovery only when all three runs finished and their evidence is available. Start with a preview.

```powershell
& $python .\recover_olist_receipt.py @batch --root $artifacts
```

To save a separate proposal after reviewing the preview, repeat the command with `--write-candidate`. This requires a local filesystem that supports hard links. The output ends in `.recovery.json` and contains a proposed receipt marked for review. The command leaves the original in place and refuses to overwrite an existing candidate. Any receipt containing valid JSON requires separate inspection, even if its identifiers disagree.

Training and recovery share a local SQLite lock beside the tracking database. The lock file can remain after the process exits. Do not delete it to force a retry. Other programs and older trainers can bypass this lock. Recovery never resumes training or fills missing results.
