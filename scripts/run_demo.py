"""2-minute defence walkthrough script for Voices of the City FastAPI & drift pipeline.

Runs in-process via ``fastapi.testclient.TestClient`` by default (zero server setup),
or targets a live ``uvicorn`` / Docker service when ``--url`` is supplied.

Usage:
    python scripts/run_demo.py
    python scripts/run_demo.py --url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _ensure_utf8_console() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _banner(step: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {step}")
    print("=" * 72)


def _post_json(client: Any, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    resp = client.post(path, json=payload)
    return resp.status_code, resp.json()


def _get_json(client: Any, path: str) -> tuple[int, dict[str, Any]]:
    resp = client.get(path)
    return resp.status_code, resp.json()


def main() -> None:
    _ensure_utf8_console()
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    parser = argparse.ArgumentParser(description="Voices of the City 2-minute live demo")
    parser.add_argument(
        "--url",
        default=None,
        help="Optional live FastAPI base URL (e.g. http://127.0.0.1:8000). Uses TestClient if omitted.",
    )
    args = parser.parse_args()

    from src.config import STAGE4_METRICS_JSON

    if args.url:
        import httpx

        client: Any = httpx.Client(base_url=args.url.rstrip("/"), timeout=10.0)
        is_local = False
        _ROUTER_CACHE = None
    else:
        from fastapi.testclient import TestClient

        from src.api import _ROUTER_CACHE, app

        client = TestClient(app)
        is_local = True

    try:
        # 1. Service health & active fair-mitigated metadata
        _banner("1/5 Health Probe & Active Fair-Mitigated Model Metadata")
        code_h, body_h = _get_json(client, "/health")
        code_i, body_i = _get_json(client, "/model-info")
        print(f"GET /health ({code_h}):", json.dumps(body_h, ensure_ascii=False))
        print(
            f"GET /model-info ({code_i}): version={body_i['model_version']}, "
            f"alpha={body_i['centering_alpha']}, val_ref_n={body_i['val_reference_n']}, "
            f"urgent={body_i['urgent_topics']}"
        )

        # 2. Multilingual live routing examples
        _banner("2/5 Live Multilingual Hotline Routing (en / ru / kk / de)")
        samples = [
            ("en", "Emergency hospital crowding and insulin shortage reported downtown."),
            ("ru", "Национальная сборная выиграла важный футбольный матч на стадионе."),
            ("kk", "Дәрігерлер мен ауруханаларда жедел жәрдем қызметі күшейтілді."),
            ("de", "Neue KI-Forschung verbessert die Energieeffizienz in Rechenzentren."),
        ]
        for lang, text in samples:
            status, out = _post_json(client, "/predict", {"text": text, "lang_hint": lang})
            assert status == 200, f"Unexpected HTTP {status}: {out}"
            print(
                f"[{lang} | {out['detected_script']}] topic={out['predicted_topic']:18s} "
                f"conf={out['confidence']:.3f} queue={out['priority_queue']:8s} "
                f"lat={out['latency_ms']:.2f}ms"
            )

        # 3. Pydantic v2 input guards
        _banner("3/5 Pydantic v2 Input Validation Guards")
        s_blank, b_blank = _post_json(client, "/predict", {"text": "  "})
        s_vec, b_vec = _post_json(client, "/predict", {"embedding": [0.1] * 10})
        print(f"Blank text -> HTTP {s_blank} (rejected cleanly)")
        print(f"10D vector -> HTTP {s_vec} (rejected cleanly; expects 384D)")
        assert s_blank == 422 and s_vec == 422

        # 4. Sub-minute version rollback demonstration
        _banner("4/5 Production Rollback Demonstration (v1 -> v0 -> v1)")
        if is_local and _ROUTER_CACHE is not None:
            prev_ver = os.environ.get("MODEL_VERSION")
            try:
                os.environ["MODEL_VERSION"] = "v0"
                _ROUTER_CACHE.clear()
                _, v0_h = _get_json(client, "/health")
                print(f"Switched MODEL_VERSION=v0 -> active={v0_h['model_version']}")

                os.environ["MODEL_VERSION"] = "v1"
                _ROUTER_CACHE.clear()
                _, v1_h = _get_json(client, "/health")
                print(f"Restored MODEL_VERSION=v1 -> active={v1_h['model_version']}")
            finally:
                if prev_ver is None:
                    os.environ.pop("MODEL_VERSION", None)
                else:
                    os.environ["MODEL_VERSION"] = prev_ver
                _ROUTER_CACHE.clear()
        else:
            print("Remote --url mode: simulate rollback by restarting container with `-e MODEL_VERSION=v0`.")

        # 5. Drift telemetry & Rollback triggers summary
        _banner("5/5 Drift Telemetry Summary (Stage 4 PSI & KS Results)")
        s4 = json.loads(STAGE4_METRICS_JSON.read_text(encoding="utf-8"))
        for row in s4["drift_scenarios"]:
            acc_str = "N/A (OOD)" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
            print(
                f"{row['scenario']:42s} | conf={row['mean_confidence']:.4f} | "
                f"acc={acc_str:9s} | max_psi={row['max_psi']:6.4f} | "
                f"max_ks={row['max_ks_stat']:.4f} | {row['alert_status']}"
            )
    finally:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()

    print("\nDemo completed cleanly.")


if __name__ == "__main__":
    main()
