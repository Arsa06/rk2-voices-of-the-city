"""FastAPI production routing microservice with Pydantic v2 validation and version rollback.

Launch locally:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
Rollback to baseline v0:
    MODEL_VERSION=v0 uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import math
import os
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.router_model import VoicesRouter, load_router

DISCLAIMER_TEXT = (
    "Automated triage assistance only. Human review is mandatory before acting on "
    "urgent health/politics queues or contested citizen submissions."
)

START_TIME = time.perf_counter()
_ROUTER_CACHE: dict[str, VoicesRouter] = {}


def get_active_router() -> VoicesRouter:
    """Resolve active router dynamically from MODEL_VERSION so rollbacks apply cleanly."""
    ver_key = os.getenv("MODEL_VERSION", "v1").strip().lower() or "v1"
    if ver_key not in _ROUTER_CACHE:
        _ROUTER_CACHE[ver_key] = load_router(ver_key)
    return _ROUTER_CACHE[ver_key]


class PredictRequest(BaseModel):
    """Validated citizen feedback payload accepting text or 384D embedding vector."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(
        default=None,
        min_length=3,
        max_length=2000,
        description="Multilingual citizen message text (English, Russian, Kazakh, or German).",
    )
    embedding: list[float] | None = Field(
        default=None,
        description="Pre-encoded 384-dimensional normalized MiniLM embedding vector.",
    )
    lang_hint: Literal["en", "ru", "kk", "de"] | None = Field(
        default=None,
        description="Optional ISO language hint; when omitted, detected automatically.",
    )

    @field_validator("text")
    @classmethod
    def check_non_blank_text(cls, v: str | None) -> str | None:
        if v is None:
            return None
        cleaned = v.strip()
        if len(cleaned) < 3:
            raise ValueError("`text` must contain at least 3 non-whitespace characters.")
        return cleaned

    @field_validator("embedding")
    @classmethod
    def check_embedding_dim(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 384:
            raise ValueError(f"`embedding` must have length 384, got {len(v)}.")
        if not all(math.isfinite(x) for x in v):
            raise ValueError("`embedding` must contain only finite floating-point numbers.")
        return v

    @model_validator(mode="after")
    def require_text_or_embedding(self) -> PredictRequest:
        if self.text is None and self.embedding is None:
            raise ValueError("Provide at least one of `text` or `embedding`.")
        return self


class PredictResponse(BaseModel):
    """Structured triage routing decision with confidence & urgent priority flag."""

    predicted_topic: str
    confidence: float
    probabilities: dict[str, float]
    priority_queue: Literal["urgent", "standard"]
    detected_script: str
    inference_mode: str
    model_version: str
    disclaimer: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Container health probe schema."""

    status: Literal["ok"]
    model_version: str
    model_loaded: bool
    topics: list[str]
    uptime_seconds: float


app = FastAPI(
    title="Voices of the City — Multilingual Citizen Feedback Router",
    description="Fairness-audited multilingual municipal triage API supporting text and 384D vector routing.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness endpoint verifying loaded model bundle."""
    try:
        router = get_active_router()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(
        status="ok",
        model_version=router.version,
        model_loaded=True,
        topics=router.topic_names,
        uptime_seconds=round(time.perf_counter() - START_TIME, 2),
    )


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return active version, mitigation parameters, and reference monitoring metadata."""
    router = get_active_router()
    return {
        "model_version": router.version,
        "centering_alpha": router.centering_alpha,
        "urgent_topics": sorted(router.urgent_topics),
        "topic_names": router.topic_names,
        "val_reference_n": router.ref_stats["val_n"],
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Route a citizen message or 384D embedding to one of 7 municipal queues."""
    t0 = time.perf_counter()
    router = get_active_router()
    if payload.embedding is not None:
        out = router.predict_embedding(payload.embedding, lang_hint=payload.lang_hint)
    else:
        assert payload.text is not None
        out = router.predict_text(payload.text, lang_hint=payload.lang_hint)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PredictResponse(**out, disclaimer=DISCLAIMER_TEXT, latency_ms=latency_ms)
