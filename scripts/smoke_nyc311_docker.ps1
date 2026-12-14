# Local end-to-end NYC 311 Docker smoke test with a trusted saved model.
# Uses a distinct loopback port and always removes its own temporary container.
# Does not create/overwrite saved model or MLflow artifacts.
param(
    [string]$ModelDir = ".\local_data\nyc311_dev_model_v1",
    [int]$Port = 18080
)
$ErrorActionPreference = "Stop"
if ($Port -lt 1024 -or $Port -gt 65535) { throw "Port must be between 1024 and 65535." }
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$model = (Resolve-Path (Join-Path $repo $ModelDir) -ErrorAction Stop).Path
if (-not (Test-Path (Join-Path $model "metadata.json")) -or
    -not (Test-Path (Join-Path $model "model.joblib"))) {
    throw "Trusted saved NYC 311 model with metadata.json and model.joblib required."
}
if ($env:NYC311_METADATA_SHA256 -notmatch '^[a-fA-F0-9]{64}$') {
    throw "Supply NYC311_METADATA_SHA256 from your trusted release record."
}
if ((Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $model "metadata.json")).Hash -ne $env:NYC311_METADATA_SHA256) {
    throw "The mounted metadata does not match the approved release."
}
$docker = Get-Command docker -ErrorAction Stop
$null = & docker info --format "{{.ServerVersion}}"
if ($LASTEXITCODE -ne 0) { throw "Docker engine is not available." }
$image = "nyc311-development-api:local"
$container = "nyc311-smoke-$PID"
$hostUrl = "http://127.0.0.1:$Port"
try {
    Push-Location $repo
    try {
        & docker build -t $image .
        if ($LASTEXITCODE -ne 0) { throw "Docker image build failed." }
    } finally { Pop-Location }
    $mountSpec = "type=bind,source=$model,target=/models/nyc311_dev_model_v1,readonly"
    $id = & docker run -d --env NYC311_METADATA_SHA256 --name $container -p "127.0.0.1:${Port}:8000" --mount $mountSpec $image
    if ($LASTEXITCODE -ne 0) { throw "Docker run failed." }
    $health = $null
    for ($i = 0; $i -lt 40; $i++) {
        try {
            $health = Invoke-RestMethod -Uri "$hostUrl/health" -TimeoutSec 3
            break
        } catch { Start-Sleep -Seconds 1 }
    }
    if ($null -eq $health -or $health.status -ne "ok") { throw "Health check failed." }
    $ready = Invoke-RestMethod -Uri "$hostUrl/ready" -TimeoutSec 15
    if ($ready.status -ne "ready" -or -not $ready.model_sha256) { throw "Readiness/model verification failed." }
    $body = Get-Content -Raw (Join-Path $repo "example_request.json")
    $prediction = Invoke-RestMethod -Uri "$hostUrl/predict" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 30
    if ($prediction.status -ne "NYC311_DEVELOPMENT_PREDICTION") {
        throw "Unexpected prediction response status."
    }
    if ($null -eq $prediction.probability_over_72h -or
        $prediction.probability_over_72h -lt 0 -or
        $prediction.probability_over_72h -gt 1) { throw "Invalid probability." }
    if ($prediction.model_sha256 -ne $ready.model_sha256) {
        throw "Prediction and readiness model checksums disagree."
    }
    if ($prediction.threshold -ne $ready.threshold) {
        throw "Prediction and readiness thresholds disagree."
    }
    [pscustomobject]@{
        status = "NYC311_DOCKER_REAL_MODEL_SMOKE_PASS"
        service = $hostUrl
        model_sha256 = $ready.model_sha256
        probability_over_72h = $prediction.probability_over_72h
        predicted_over_72h = $prediction.predicted_over_72h
        threshold = $prediction.threshold
        message = "Real model loaded and POST /predict succeeded in the local container."
    } | ConvertTo-Json -Depth 5
}
finally {
    & docker rm -f $container 2>$null | Out-Null
}
