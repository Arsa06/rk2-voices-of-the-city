"""FastAPI production routing microservice with Pydantic v2 validation and version rollback.

Launch locally:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
Rollback to baseline v0:
    MODEL_VERSION=v0 uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import importlib.util
import math
import os
import time
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.config import EMBED_MODEL_NAME
from src.router_model import VoicesRouter, detect_script, load_router
from src.web_ui import INDEX_HTML

DISCLAIMER_TEXT = (
    "Automated triage assistance only. Human review is mandatory before acting on "
    "urgent health/politics queues or contested citizen submissions."
)

START_TIME = time.perf_counter()
_ROUTER_CACHE: dict[str, VoicesRouter] = {}
_MINILM_CACHE: dict[str, Any] = {}


def _is_minilm_available() -> bool:
    """Return True only when sentence_transformers is installed locally (not in lean Docker)."""
    return importlib.util.find_spec("sentence_transformers") is not None


def _encode_minilm(text: str) -> list[float]:
    """Lazily load MiniLM-L12-v2 once and return a normalized 384D vector."""
    if not _is_minilm_available():
        raise HTTPException(
            status_code=503,
            detail="Live MiniLM encoding requires sentence-transformers + torch (disabled in lean API container).",
        )
    if "encoder" not in _MINILM_CACHE:
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer

        _MINILM_CACHE["encoder"] = SentenceTransformer(EMBED_MODEL_NAME)
    vec = _MINILM_CACHE["encoder"].encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
    return vec.astype(float).tolist()


def get_active_router(version_override: str | None = None) -> VoicesRouter:
    """Resolve active router dynamically from override or MODEL_VERSION so rollbacks apply cleanly."""
    raw_ver = version_override if version_override is not None else os.getenv("MODEL_VERSION", "v1")
    ver_key = raw_ver.strip().lower() or "v1"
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
    use_minilm: bool = Field(
        default=False,
        description="Encode input text via live MiniLM-L12-v2 when available locally.",
    )
    model_version: Literal["v0", "v1"] | None = Field(
        default=None,
        description="Optional router override ('v1' fair-mitigated or 'v0' raw baseline).",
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


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root_ui() -> HTMLResponse:
    """Serve interactive citizen feedback testing dashboard."""
    return HTMLResponse(content=INDEX_HTML)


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
        "minilm_available": _is_minilm_available(),
        "minilm_model": EMBED_MODEL_NAME,
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Route a citizen message or 384D embedding to one of 7 municipal queues."""
    t0 = time.perf_counter()
    router = get_active_router(payload.model_version)
    if payload.embedding is not None:
        out = router.predict_embedding(payload.embedding, lang_hint=payload.lang_hint)
    elif payload.use_minilm:
        assert payload.text is not None
        lang_detected = router.detect_language(payload.text, lang_hint=payload.lang_hint)
        vec = _encode_minilm(payload.text)
        out = router.predict_embedding(vec, lang_hint=lang_detected)
        out["detected_script"] = detect_script(payload.text)
        out["inference_mode"] = "minilm_384d_live"
    else:
        assert payload.text is not None
        out = router.predict_text(payload.text, lang_hint=payload.lang_hint)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PredictResponse(**out, disclaimer=DISCLAIMER_TEXT, latency_ms=latency_ms)
