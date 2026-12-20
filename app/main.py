"""FastAPI service for the ETA model, the cancel-risk model and the support assistant.

Run locally from the repository root:  PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Both saved pipelines start with FunctionTransformer(build_features, kw_args={"freq_counts": ...}), so the service
calls exactly the same feature code as training (no training-serving skew) and never recomputes the counts.
"""
import hashlib
import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from mlops.monitoring import METRICS, Timer, log_prediction
from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RAW_INPUT_COLS

ETA_PATH, CANCEL_PATH = "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib"
THRESH_PATH, ETA_META_PATH = "models/cancel_threshold.json", "models/eta_meta.json"


def _version(path):
    with open(path, "rb") as f:
        return "sha256:" + hashlib.sha256(f.read()).hexdigest()[:12]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Models are loaded once at start-up from models/ (trusted, hash-checked files produced by Part B).
    app.state.eta = joblib.load(ETA_PATH)
    app.state.cancel = joblib.load(CANCEL_PATH)
    app.state.threshold = float(json.load(open(THRESH_PATH))["threshold"])
    app.state.eta_rmse = float(json.load(open(ETA_META_PATH))["cv_rmse_min"])
    app.state.versions = {"eta": _version(ETA_PATH), "cancel_risk": _version(CANCEL_PATH)}
    yield


app = FastAPI(title="Order Intelligence API", version="1.0", lifespan=lifespan)


class Order(BaseModel):
    """Order features known when the estimate is shown (see the Part B leakage register). No customer identifier."""
    restaurant_id: int = Field(ge=1, le=240)
    order_ts: datetime
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1, le=100)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0, le=50)
    rider_load: int = Field(ge=0, le=20)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def _frame(order: Order):
    row = order.model_dump()
    row["order_ts"] = row["order_ts"].strftime("%Y-%m-%d %H:%M:%S")
    return pd.DataFrame([row])[RAW_INPUT_COLS]


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    METRICS.record_error()
    # echo only where and why validation failed, never the submitted values
    detail = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": detail})


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"file": ETA_PATH, "version": app.state.versions["eta"],
                               "estimator": type(app.state.eta.named_steps["model"]).__name__},
                       "cancel_risk": {"file": CANCEL_PATH, "version": app.state.versions["cancel_risk"],
                                       "estimator": type(app.state.cancel.named_steps["model"]).__name__,
                                       "threshold": app.state.threshold}},
            "request_features": RAW_INPUT_COLS,
            "engineered_features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES},
            "metrics": METRICS.snapshot()}


@app.post("/predict/eta")
def predict_eta(order: Order):
    with Timer() as t:
        eta = float(app.state.eta.predict(_frame(order))[0])
    METRICS.record(t.ms)
    log_prediction("/predict/eta", app.state.versions["eta"], round(eta, 3),
                   {"plus_minus_min": round(app.state.eta_rmse, 2)}, t.ms)
    return {"eta_minutes": eta, "model_version": app.state.versions["eta"]}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    with Timer() as t:
        p = float(app.state.cancel.predict_proba(_frame(order))[0, 1])
        flag = int(p >= app.state.threshold)
    METRICS.record(t.ms, flag=flag)
    log_prediction("/predict/cancel-risk", app.state.versions["cancel_risk"], {"probability": round(p, 6), "flag": flag},
                   round(max(p, 1 - p), 4), t.ms)
    return {"cancel_probability": p, "flag": flag, "threshold": app.state.threshold,
            "model_version": app.state.versions["cancel_risk"]}


@app.post("/support/ask")
def support_ask(q: Question):
    with Timer() as t:
        try:
            from app.assistant import answer
            out = answer(q.question)
        except Exception as exc:  # e.g. no Chroma store and no model download possible
            from app.assistant import REFUSAL
            out = {"answer": REFUSAL, "refused": True, "sources": [],
                   "guardrails": {"error": f"assistant unavailable: {type(exc).__name__}"}}
    METRICS.record(t.ms)
    log_prediction("/support/ask", "assistant", {"refused": out["refused"], "sources": out["sources"]},
                   out["guardrails"].get("top_dense_similarity"), t.ms)
    return {"answer": out["answer"], "refused": out["refused"], "sources": out["sources"], "guardrails": out["guardrails"]}
