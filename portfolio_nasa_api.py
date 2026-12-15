"""Local simulated-engine lookup API in the isolated NASA runtime."""

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from portfolio_nasa import load_lookup


class EngineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    subset: Literal["FD001", "FD002", "FD003", "FD004"]
    unit: int = Field(strict=True, ge=1, le=100000)
    cycle: int | None = Field(default=None, strict=True, ge=1)


def create_app(lookup=None):
    api = FastAPI(title="NASA simulated engine lookup", version="0.1.0")

    def service():
        try:
            return lookup if lookup is not None else load_lookup(
                os.environ["NASA_ARCHIVE"], os.environ["NASA_MODEL_DIR"],
                os.environ["NASA_METADATA_SHA256"])
        except Exception:
            raise HTTPException(503, "Verified NASA archive or model is unavailable") from None

    @api.get("/ready")
    def ready():
        service()
        return {"status": "ready", "scope": "simulation research only"}

    @api.get("/catalog")
    def catalog():
        return service().catalog()

    @api.get("/example")
    def example():
        return service().example()

    @api.post("/predict")
    def predict(request: EngineRequest):
        try:
            return service().predict(request.subset, request.unit, request.cycle)
        except HTTPException:
            raise
        except KeyError:
            raise HTTPException(404, "Simulated test engine not found") from None
        except ValueError:
            raise HTTPException(422, "Cycle or engine features are outside the supported input") from None
        except Exception:
            raise HTTPException(503, "NASA inference unavailable") from None

    return api


app = create_app()
