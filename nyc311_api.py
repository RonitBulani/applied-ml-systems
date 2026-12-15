"""Development-only HTTP wrapper for the existing NYC 311 inference module.

Launch on localhost only; model scores are not validated for all incoming 311 calls.
"""
import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from predict_nyc311 import EXPECTED_FIELDS, load_verified_model, predict, release_pin

app = FastAPI(title="NYC 311 Development Inference API", version="0.1.0",
              description="Research/development scores for a historical completed-case cohort; not a production decision service.")


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    created_date: str = Field(
        max_length=26,
        description="New York local YYYY-MM-DDTHH:MM, optional seconds and 1–6 fractional digits. "
                    "A space may replace T. Omit offsets. Ambiguous and nonexistent times are rejected.",
    )
    complaint_type: str | None = Field(default=None, max_length=200)
    borough: str | None = Field(default=None, max_length=200)
    channel: str | None = Field(default=None, max_length=200)


@lru_cache(maxsize=1)
def get_model():
    model_dir = Path(os.environ.get("NYC311_MODEL_DIR", "local_data/nyc311_dev_model_v1"))
    return load_verified_model(model_dir, trusted_metadata_sha256=release_pin())


@app.get("/health")
def health():
    return {"status": "ok", "service": "nyc311-development-api"}


@app.get("/ready")
def ready():
    try:
        _, metadata = get_model()
    except Exception:
        # Avoid displaying internal filesystem paths in HTTP responses.
        raise HTTPException(status_code=503, detail="Model is unavailable or incompatible") from None
    return {"status": "ready", "model_sha256": metadata["model_sha256"],
            "threshold": float(metadata["threshold"])}


@app.get("/options")
def options():
    """Return categorical choices from the verified fitted encoder."""
    try:
        model, _ = get_model()
        steps = model.named_steps
        if "encode" in steps:
            transformer = steps["encode"]
            name, pipeline, columns = transformer.transformers_[0]
            if name != "categories" or list(columns) != list(range(len(EXPECTED_FIELDS))):
                raise ValueError("Unexpected fitted feature order")
            encoder = pipeline.named_steps["onehot"]
        else:
            encoder = steps["onehotencoder"]
        categories = encoder.categories_
        if len(categories) != len(EXPECTED_FIELDS):
            raise ValueError("Unexpected fitted feature count")
        result = {}
        for field, values in zip(EXPECTED_FIELDS[:3], categories[:3]):
            if not len(values) or any(not isinstance(v, str) or not 0 < len(v) <= 200 for v in values):
                raise ValueError("Invalid fitted category")
            result[field] = sorted(set(values))
        return result
    except Exception:
        raise HTTPException(status_code=503, detail="Fitted categories are unavailable") from None


@app.post("/predict")
def predict_request(request: PredictionRequest):
    try:
        model, metadata = get_model()
    except Exception:
        raise HTTPException(status_code=503, detail="Model is unavailable or incompatible") from None
    try:
        return predict(model, metadata, request.model_dump())
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        raise HTTPException(status_code=422, detail="Invalid request values or model prediction") from None
