"""Local historical Olist lookup service; no writes to the experiment store."""

import os
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from portfolio_olist import load_lookup, UnsupportedOrder


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^[0-9a-f]{32}$")


def create_app(lookup=None):
    api = FastAPI(title="Olist historical order lookup", version="0.1.0")

    def service():
        try:
            return lookup if lookup is not None else load_lookup(os.environ["OLIST_DATA_DIR"])
        except Exception:
            raise HTTPException(503, "Verified historical Olist data is unavailable") from None

    @api.get("/ready")
    def ready():
        service()
        return {"status": "ready", "scope": "historical delivered orders"}

    @api.get("/example")
    def example(position: Literal["high", "middle", "low"] = "high"):
        try:
            return service().example(position)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(503, "Historical model verification failed") from None

    @api.post("/predict")
    def predict(request: OrderRequest):
        try:
            return service().predict(request.order_id)
        except HTTPException:
            raise
        except KeyError:
            raise HTTPException(404, "Order not found in the eligible historical cohort") from None
        except UnsupportedOrder:
            raise HTTPException(422, "Order is outside the five evaluated purchase months") from None
        except Exception:
            raise HTTPException(503, "Historical model verification failed") from None

    return api


app = create_app()
