"""Automated pytest suite for Stage 4 FastAPI router, rollback, drift PSI/KS, and split integrity."""

from __future__ import annotations

import csv
from collections import defaultdict

import numpy as np
from fastapi.testclient import TestClient

from src.api import _ROUTER_CACHE, app
from src.config import DATASET_CSV, EMBEDDINGS_NPY
from src.router_model import compute_ks_drift, compute_psi, psi_status

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert len(body["topics"]) == 7


def test_predict_english_urgent_health() -> None:
    resp = client.post(
        "/predict",
        json={"text": "Severe hospital emergency wait times and medicine shortage reported."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_topic"] in {
        "entertainment", "geography", "health", "politics", "science/technology", "sports", "travel",
    }
    assert 0.0 <= body["confidence"] <= 1.0
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.02
    assert body["detected_script"] == "Latin"


def test_predict_kazakh_cyrillic() -> None:
    resp = client.post(
        "/predict",
        json={"text": "Дәрігерлер мен ауруханаларда жедел жәрдем қызметі күшейтілді."},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["detected_script"] == "Cyrillic"
    assert body["inference_mode"] == "text_tfidf"


def test_predict_russian_and_german() -> None:
    for txt, exp_script in (
        ("Национальная сборная выиграла важный футбольный матч на стадионе.", "Cyrillic"),
        ("Neue wissenschaftliche Entdeckungen in der Medizin und Biologie.", "Latin"),
    ):
        r = client.post("/predict", json={"text": txt})
        assert r.status_code == 200
        assert r.json()["detected_script"] == exp_script


def test_predict_embedding_384d_vector() -> None:
    X = np.load(EMBEDDINGS_NPY)
    vec = X[0].tolist()
    resp = client.post("/predict", json={"embedding": vec, "lang_hint": "en"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["inference_mode"] == "embedding"
    assert body["priority_queue"] in {"urgent", "standard"}


def test_validation_rejects_empty_and_bad_embedding() -> None:
    r_empty = client.post("/predict", json={})
    assert r_empty.status_code == 422

    r_blank = client.post("/predict", json={"text": "   "})
    assert r_blank.status_code == 422

    r_bad_vec = client.post("/predict", json={"embedding": [0.1] * 10})
    assert r_bad_vec.status_code == 422


def test_model_version_rollback_switch(monkeypatch) -> None:
    _ROUTER_CACHE.clear()
    monkeypatch.setenv("MODEL_VERSION", "v0")
    r_v0 = client.get("/health")
    assert r_v0.status_code == 200
    assert r_v0.json()["model_version"] == "v0.9-raw-baseline"

    monkeypatch.setenv("MODEL_VERSION", "v1")
    r_v1 = client.get("/health")
    assert r_v1.status_code == 200
    assert r_v1.json()["model_version"] == "v1.0-fair-mitigated"


def test_psi_invariance_and_drift_alert() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=500)
    same = ref.copy()
    shifted = rng.normal(2.2, 1.0, size=500)

    psi_same = compute_psi(ref, same)
    psi_shift = compute_psi(ref, shifted)
    assert psi_same < 1e-4
    assert psi_status(psi_same) == "OK"
    assert psi_shift > 0.25
    assert psi_status(psi_shift) == "ALERT"


def test_ks_drift_significance() -> None:
    rng = np.random.default_rng(42)
    ref = rng.normal(0.0, 1.0, size=400)
    shifted = rng.normal(1.2, 1.0, size=400)
    d_stat, p_val = compute_ks_drift(ref, shifted)
    assert d_stat > 0.35
    assert p_val < 1e-6


def test_dataset_parallel_group_split_integrity() -> None:
    splits_by_group: dict[str, set[str]] = defaultdict(set)
    n_rows = 0
    with DATASET_CSV.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            n_rows += 1
            splits_by_group[row["parallel_group"]].add(row["split"])
    assert n_rows == 3596
    assert all(len(splits) == 1 for splits in splits_by_group.values())


def test_root_ui_serves_html() -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "Voices of the City" in resp.text


def test_model_info_and_version_override() -> None:
    info = client.get("/model-info")
    assert info.status_code == 200
    assert isinstance(info.json()["minilm_available"], bool)

    r_v0 = client.post(
        "/predict",
        json={"text": "Hospital emergency crowding reported.", "model_version": "v0"},
    )
    assert r_v0.status_code == 200
    assert r_v0.json()["model_version"] == "v0.9-raw-baseline"

    r_v1 = client.post(
        "/predict",
        json={"text": "Hospital emergency crowding reported.", "model_version": "v1"},
    )
    assert r_v1.status_code == 200
    assert r_v1.json()["model_version"] == "v1.0-fair-mitigated"
