"""REST API (FastAPI). Run: uvicorn factorypulse.api:app --reload   then open http://localhost:8000/docs"""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from .service import fleet_top_risk, load_bundle, predict_machine


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_bundle()          # fail fast at startup if the model is missing
    yield


app = FastAPI(title="FactoryPulse API", version=__version__,
              description="24 h equipment-failure risk with SHAP explanations.", lifespan=lifespan)


class PredictRequest(BaseModel):
    machine_id: int = Field(..., ge=1, le=100, examples=[42])
    as_of: str | None = Field(None, description="ISO timestamp; default = latest data",
                              examples=["2015-11-15 06:00:00"])


class Driver(BaseModel):
    feature: str
    value: float
    shap: float
    direction: Literal["raises risk", "lowers risk"]
    plain_english: str


class PredictResponse(BaseModel):
    machine_id: int
    as_of: str
    data_age_hours: float
    stale: bool
    failure_prob_24h: float = Field(..., ge=0, le=1)
    alert: bool
    threshold: float
    likely_component: str
    component_probs: dict[str, float]
    top_drivers: list[Driver]
    model: str
    explanation: str


class ExplainResponse(BaseModel):
    machine_id: int
    as_of: str
    failure_prob_24h: float
    explanation: str = Field(..., description="Plain-English summary for technicians and managers")
    drivers: list[Driver]


class FleetItem(BaseModel):
    machine_id: int
    as_of: str
    failure_prob_24h: float
    alert: bool
    model: str
    age_years: int


@app.get("/health")
def health() -> dict[str, str]:
    b = load_bundle()
    return {"status": "ok", "model": b["model_name"], "trained_at": b["trained_at"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    try:
        return PredictResponse(**predict_machine(req.machine_id, req.as_of))
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/explain/{machine_id}", response_model=ExplainResponse)
def explain(machine_id: int, as_of: str | None = None, top_k: int = Query(5, ge=1, le=15)) -> ExplainResponse:
    """SHAP explanation of one machine's risk, in numbers and in plain English."""
    if not 1 <= machine_id <= 100:
        raise HTTPException(status_code=422, detail="machine_id must be 1-100")
    try:
        p = predict_machine(machine_id, as_of, top_k=top_k)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    return ExplainResponse(machine_id=p["machine_id"], as_of=p["as_of"], failure_prob_24h=p["failure_prob_24h"],
                           explanation=p["explanation"], drivers=[Driver(**d) for d in p["top_drivers"]])


@app.get("/fleet/top-risk", response_model=list[FleetItem])
def top_risk(as_of: str | None = None, n: int = Query(10, ge=1, le=100)) -> list[FleetItem]:
    return [FleetItem(**x) for x in fleet_top_risk(as_of, n)]
