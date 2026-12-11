"""Stage 4: MLOps Experiment Tracking (MLflow), Drift Simulation (PSI + KS) & Serving Benchmarks.

Evaluates 4 realistic telemetry regimes against held-out validation reference (N=396) using
real `paraphrase-multilingual-MiniLM-L12-v2` embeddings:
    1. Clean In-Distribution (`test`, N=396)
    2. Drift A — Urban Slang & Code-Switching (Data / Covariate Drift, N=396)
    3. Drift B — Unseen Emerging Municipal Complaints (Concept / Novel-Topic Drift, N=160)
    4. Drift C — Demographic Surge (70% Kazakh traffic mix shift, N=200)

Logs model versions and drift telemetry into local MLflow tracking, benchmarks 100 live
FastAPI `/predict` calls via TestClient, and generates publication-quality Okabe-Ito plots.

Usage:
    python -m src.stage4_mlops
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import json
import time
from typing import Any

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from scipy.stats import entropy
from sentence_transformers import SentenceTransformer

from src.api import app
from src.config import (
    EMBED_MODEL_NAME,
    PALETTE,
    RES_DIR,
    ROOT,
    SEED,
    STAGE4_METRICS_JSON,
    THESIS_STATEMENT,
    apply_style,
    ensure_dirs,
    save_fig,
    set_seed,
)
from src.router_model import (
    LANG_ORDER,
    PSI_ALERT,
    PSI_MONITOR,
    V0_PATH,
    V1_PATH,
    compute_categorical_psi,
    compute_ks_drift,
    compute_non_ascii_ratio,
    compute_psi,
    load_router,
    psi_status,
)
from src.stage2_generative import load_splits


def _inject_urban_slang(texts: list[str], langs: list[str]) -> list[str]:
    """Inject realistic multilingual urban slang, hashtags, and code-switching."""
    injections = {
        "en": [" idk tbh #cityfail ", " asap digga wtf @hotline ", " legit broke rn #almaty "],
        "ru": [" лол кз ваще жесть ", " крч асап чекните #город ", " краш тест инфа сотка "],
        "kk": [" шын ба бро #алматы ", " крч тездетіңізші пж ", " хз қиын жағдай #hotline "],
        "de": [" digga idk #stadtchaos ", " lol krass asap bitte ", " ehre bruder #almaty "],
    }
    out = []
    for i, (txt, lg) in enumerate(zip(texts, langs)):
        tag = injections.get(lg, injections["en"])[i % 3]
        words = txt.split()
        mid = len(words) // 2
        perturbed = " ".join(words[:mid]) + tag + " ".join(words[mid:])
        out.append(perturbed.strip())
    return out


def _build_emerging_topic_corpus() -> tuple[list[str], list[str]]:
    """Create 160 multilingual citizen messages on emerging unseen municipal issues (40 per lang)."""
    templates = {
        "en": [
            "Rented e-scooters blocked the sidewalk outside metro exit #urbanmobility day",
            "QR bus validator rejected transit pass twice this morning near district",
            "Smart heating meter billed triple normal tariff during October cold snap at street",
            "District central heating pipes burst leaving building cold overnight near block",
        ],
        "ru": [
            "Прокатные электросамокаты перекрыли тротуар возле выхода из метро на участке",
            "QR-валидатор в автобусе дважды выдал ошибку при оплате проезда утром на маршруте",
            "Умный счётчик отопления начислил тройной тариф за октябрь в доме на квартале",
            "Прорыв трубы центрального отопления оставил подъезд без тепла на улице",
        ],
        "kk": [
            "Жалдамалы электросамокаттар метро шығаберісіндегі тротуарды жауып тастады ауданда",
            "Автобустағы QR-валидатор таңертең жолақы төлеу кезінде екі рет қате берді бағытта",
            "Ақылды жылу есептегіші қазан айында үш есе тариф есептеп жіберді көшеде",
            "Орталық жылу құбыры жарылып үй түнде жылусыз қалды шағын ауданда",
        ],
        "de": [
            "Leih-E-Scooter blockierten den Gehweg vor dem U-Bahn-Ausgang am Bezirk",
            "Der QR-Validator im Bus lehnte heute Morgen das Ticket zweimal ab auf Linie",
            "Der intelligente Heizungszähler berechnete im Oktober den dreifachen Tarif in Straße",
            "Fernwärmerohr geplatzt sodass das Gebäude nachts kalt blieb im Block",
        ],
    }
    texts, langs = [], []
    for rep in range(10):
        for lg in LANG_ORDER:
            for j, base in enumerate(templates[lg]):
                texts.append(f"{base} {rep * 10 + j + 101}.")
                langs.append(lg)
    return texts, langs


def run_drift_and_mlflow(return_viz: bool = False) -> Any:
    """Run MiniLM-encoded drift experiments, log MLflow runs, and benchmark FastAPI latency."""
    t0 = time.perf_counter()
    ensure_dirs()
    set_seed(SEED)

    r_v0 = load_router("v0")
    r_v1 = load_router("v1")
    splits = load_splits()
    df = splits["df"]
    te = splits["test_idx"]

    texts_te = df.iloc[te]["text"].tolist()
    langs_te = df.iloc[te]["lang_code"].tolist()
    y_te = splits["y_test"]
    X_te_clean = splits["X_test"]

    # Reference stats computed on untouched validation (N=396) during Stage 4 build
    ref = r_v1.ref_stats
    ref_pc = ref["pc_scores_5d"]
    ref_non_ascii = ref["non_ascii_ratio"]
    ref_wc = ref["word_count"]
    ref_conf = ref["conf_top1"]
    ref_langs = ref["lang_counts"]

    # Real MiniLM encoder for unseen perturbed & emerging texts
    encoder = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    slang_texts = _inject_urban_slang(texts_te, langs_te)
    X_slang = encoder.encode(slang_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    novel_texts, novel_langs = _build_emerging_topic_corpus()
    X_novel = encoder.encode(novel_texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    # Drift C: Kazakh traffic surge (70% kk, 10% each en/ru/de, N=200)
    rng = np.random.default_rng(SEED)
    kk_pos = np.where(np.array(langs_te) == "kk")[0]
    other_pos = {lg: np.where(np.array(langs_te) == lg)[0] for lg in ("en", "ru", "de")}
    surge_idx = np.concatenate(
        [
            rng.choice(kk_pos, size=140, replace=True),
            rng.choice(other_pos["en"], size=20, replace=False),
            rng.choice(other_pos["ru"], size=20, replace=False),
            rng.choice(other_pos["de"], size=20, replace=False),
        ]
    )
    surge_texts = [texts_te[i] for i in surge_idx]
    surge_langs = [langs_te[i] for i in surge_idx]
    X_surge = X_te_clean[surge_idx]
    y_surge = y_te[surge_idx]

    scenarios = [
        ("Clean In-Distribution (Test)", texts_te, langs_te, X_te_clean, y_te),
        ("Drift A: Slang & Code-Switch (Covariate)", slang_texts, langs_te, X_slang, y_te),
        ("Drift B: Emerging Novel Topic (Concept)", novel_texts, novel_langs, X_novel, None),
        ("Drift C: Kazakh Surge 70% (Demographic)", surge_texts, surge_langs, X_surge, y_surge),
    ]

    mlruns_dir = ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(mlruns_dir.resolve().as_uri())
    mlflow.set_experiment("voices_of_the_city_rk2")

    drift_rows = []
    conf_vectors: dict[str, np.ndarray] = {}

    for name_r, r_obj, art_path, tag_stage in (
        ("router_v0_baseline", r_v0, V0_PATH, "baseline"),
        ("router_v1_fair_mitigated", r_v1, V1_PATH, "production"),
    ):
        X_in = r_obj.center_embeddings(X_te_clean, [r_obj.detect_language(t) for t in texts_te])
        preds = r_obj.embed_clf.predict(X_in)
        acc = float(np.mean(preds == y_te))
        with mlflow.start_run(run_name=name_r):
            mlflow.log_params({"model_version": r_obj.version, "centering_alpha": r_obj.centering_alpha, "stage_tag": tag_stage})
            mlflow.log_metrics({"test_accuracy": round(acc, 4), "artifact_size_mb": round(art_path.stat().st_size / 1e6, 3)})

    # Evaluate all 4 drift scenarios using production router v1 + Bonferroni over 6 tests
    num_ks_tests = 6
    for sc_name, sc_texts, sc_langs, sc_X, sc_y in scenarios:
        detected_langs = [r_v1.detect_language(t) for t in sc_texts]
        X_centered = r_v1.center_embeddings(sc_X, detected_langs)
        probs = r_v1.embed_clf.predict_proba(X_centered)
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        ent = np.array([float(entropy(p) / np.log(len(r_v1.topic_names))) for p in probs])
        conf_vectors[sc_name] = confs

        pc_cur = r_v1.pca_ref.transform(sc_X)
        na_cur = np.array([compute_non_ascii_ratio(t) for t in sc_texts], dtype=np.float32)
        wc_cur = np.array([len(t.split()) for t in sc_texts], dtype=np.float32)
        lang_cur_cnt = {lg: detected_langs.count(lg) for lg in LANG_ORDER}

        psi_pc1 = compute_psi(ref_pc[:, 0], pc_cur[:, 0])
        psi_pc2 = compute_psi(ref_pc[:, 1], pc_cur[:, 1])
        psi_na = compute_psi(ref_non_ascii, na_cur)
        psi_wc = compute_psi(ref_wc, wc_cur)
        psi_conf = compute_psi(ref_conf, confs)
        psi_lang = compute_categorical_psi(ref_langs, lang_cur_cnt)
        max_psi = max(psi_pc1, psi_pc2, psi_na, psi_wc, psi_conf, psi_lang)

        ks_pc1_d, ks_pc1_p = compute_ks_drift(ref_pc[:, 0], pc_cur[:, 0])
        ks_conf_d, ks_conf_p = compute_ks_drift(ref_conf, confs)
        ks_na_d, ks_na_p = compute_ks_drift(ref_non_ascii, na_cur)
        min_ks_p_bonf = min(1.0, min(ks_pc1_p, ks_conf_p, ks_na_p) * num_ks_tests)
        max_ks_d = max(ks_pc1_d, ks_conf_d, ks_na_d)

        acc_sc = round(float(np.mean(preds == sc_y)), 4) if sc_y is not None else None
        status = psi_status(max_psi)

        row = {
            "scenario": sc_name,
            "n_samples": len(sc_texts),
            "accuracy": acc_sc,
            "mean_confidence": round(float(np.mean(confs)), 4),
            "mean_norm_entropy": round(float(np.mean(ent)), 4),
            "psi_pc1": round(psi_pc1, 4),
            "psi_pc2": round(psi_pc2, 4),
            "psi_non_ascii": round(psi_na, 4),
            "psi_word_count": round(psi_wc, 4),
            "psi_confidence": round(psi_conf, 4),
            "psi_lang_mix": round(psi_lang, 4),
            "max_psi": round(max_psi, 4),
            "max_ks_stat": round(max_ks_d, 4),
            "ks_bonferroni_p": float(f"{min_ks_p_bonf:.3e}"),
            "alert_status": status,
        }
        drift_rows.append(row)

        with mlflow.start_run(run_name=f"drift_{sc_name.split(':')[0].lower().replace(' ', '_')}"):
            mlflow.log_params({"scenario": sc_name, "n_samples": len(sc_texts), "alert_status": status})
            mlflow.log_metrics(
                {
                    "max_psi": row["max_psi"],
                    "psi_pc1": row["psi_pc1"],
                    "psi_confidence": row["psi_confidence"],
                    "psi_lang_mix": row["psi_lang_mix"],
                    "max_ks_stat": row["max_ks_stat"],
                    "mean_confidence": row["mean_confidence"],
                    **({"accuracy": acc_sc} if acc_sc is not None else {}),
                }
            )

    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(RES_DIR / "stage4_drift_metrics.csv", index=False)

    # Export MLflow tracking table cleanly for repository inspection
    exp = mlflow.get_experiment_by_name("voices_of_the_city_rk2")
    runs_df = mlflow.search_runs(experiment_ids=[exp.experiment_id])
    keep_cols = [c for c in runs_df.columns if c.startswith(("tags.mlflow.runName", "metrics.", "params.", "status"))]
    mlflow_summary = runs_df[keep_cols].copy()
    mlflow_summary.to_csv(RES_DIR / "stage4_mlflow_runs.csv", index=False)

    # Benchmark 100 live FastAPI TestClient requests across languages and vector mode
    client = TestClient(app)
    sample_queries = [
        {"text": "Hospital emergency room wait times increased dangerously this week."},
        {"text": "Жедел жәрдем ауруханасы дәрі-дәрмек жетіспеушілігін хабарлады."},
        {"text": "Городской транспорт и дороги требуют срочного ремонта после зимы."},
        {"text": "Öffentliche Verkehrsmittel und Schulen brauchen dringend mehr Investitionen."},
        {"embedding": X_te_clean[0].tolist()},
    ]
    latencies_ms = []
    for i in range(100):
        q = sample_queries[i % len(sample_queries)]
        t_req = time.perf_counter()
        resp = client.post("/predict", json=q)
        if resp.status_code != 200:
            raise RuntimeError(f"Benchmark /predict failed with status {resp.status_code}: {resp.text}")
        latencies_ms.append((time.perf_counter() - t_req) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=float)
    latency_stats = {
        "n_requests": 100,
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
        "mean_ms": round(float(np.mean(lat_arr)), 2),
    }

    _plot_drift_psi_ks(drift_df)
    _plot_confidence_and_latency(conf_vectors, lat_arr)

    payload = {
        "thesis": THESIS_STATEMENT,
        "psi_thresholds": {"monitor": PSI_MONITOR, "alert": PSI_ALERT},
        "drift_scenarios": drift_rows,
        "latency_benchmark": latency_stats,
        "mlflow_runs_logged": int(len(mlflow_summary)),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    STAGE4_METRICS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Stage 4 completed cleanly in {payload['elapsed_seconds']}s ({latency_stats}).")
    if return_viz:
        return payload, drift_df, mlflow_summary, conf_vectors, lat_arr
    return payload


def _plot_drift_psi_ks(drift_df: pd.DataFrame, close: bool = True) -> plt.Figure:
    """Plot feature-level PSI comparison and KS statistical significance across scenarios."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.1))

    short_sc = ["Clean Test", "Slang\n(Data Drift)", "Novel Topic\n(Concept)", "KK Surge 70%\n(Demographic)"]
    x = np.arange(len(drift_df))
    w = 0.20
    for idx, (col_name, lbl, col) in enumerate(
        [
            ("psi_pc1", "Embedding PC1 PSI", PALETTE["blue"]),
            ("psi_confidence", "Confidence PSI", PALETTE["vermilion"]),
            ("psi_non_ascii", "Non-ASCII Script PSI", PALETTE["teal"]),
            ("psi_lang_mix", "Language Mix PSI", PALETTE["orange"]),
        ]
    ):
        axes[0].bar(x + (idx - 1.5) * w, drift_df[col_name], width=w, color=col, label=lbl)
    axes[0].axhline(PSI_MONITOR, color=PALETTE["orange"], linestyle="--", linewidth=1.3, label="Monitor (0.10)")
    axes[0].axhline(PSI_ALERT, color=PALETTE["vermilion"], linestyle=":", linewidth=1.6, label="Alert (0.25)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short_sc)
    axes[0].set_yscale("log")
    axes[0].set_ylim(5e-3, max(10.0, float(drift_df["max_psi"].max()) * 2.0))
    axes[0].set_ylabel("Population Stability Index (PSI, log scale)")
    axes[0].set_title("A. Multi-Feature PSI Across Production Drift Regimes")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=7.6)

    neg_log_p = -np.log10(np.clip(drift_df["ks_bonferroni_p"].to_numpy(dtype=float), 1e-20, 1.0))
    ax_d = axes[1]
    b1 = ax_d.bar(x - 0.18, drift_df["max_ks_stat"], width=0.36, color=PALETTE["navy"], label="Max KS D-stat")
    ax_d.set_xticks(x)
    ax_d.set_xticklabels(short_sc)
    ax_d.set_ylabel("Max Two-Sample KS D-Statistic", color=PALETTE["navy"])
    ax_d.set_ylim(0, 1.05)
    ax_p = ax_d.twinx()
    ax_p.spines["top"].set_visible(False)
    b2 = ax_p.bar(x + 0.18, neg_log_p, width=0.36, color=PALETTE["sky"], label="-log10(Bonferroni p)")
    ax_p.axhline(-np.log10(0.05), color=PALETTE["vermilion"], linestyle="--", linewidth=1.3)
    ax_p.set_ylabel("-log10(Adjusted KS p-value)", color=PALETTE["blue"])
    ax_d.set_title("B. Kolmogorov-Smirnov Drift Magnitude & Significance")
    ax_d.legend(handles=[b1, b2], labels=["Max KS D-stat", "-log10(Bonferroni p)"], loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8.0)

    fig.suptitle("Figure 1. Production Drift Detection: PSI Thresholds and KS Hypothesis Tests", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage4_drift_psi_ks.png", close=close)
    return fig


def _plot_confidence_and_latency(conf_vectors: dict[str, np.ndarray], lat_arr: np.ndarray, close: bool = True) -> plt.Figure:
    """Plot prediction confidence collapse under concept drift and FastAPI latency CDF/hist."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9))

    labels_map = [
        ("Clean In-Distribution (Test)", "Clean Test", PALETTE["blue"]),
        ("Drift A: Slang & Code-Switch (Covariate)", "Slang Drift", PALETTE["orange"]),
        ("Drift B: Emerging Novel Topic (Concept)", "Novel Topic", PALETTE["vermilion"]),
        ("Drift C: Kazakh Surge 70% (Demographic)", "KK Surge 70%", PALETTE["teal"]),
    ]
    data_conf = [conf_vectors[k] for k, _, _ in labels_map]
    bp = axes[0].boxplot(
        data_conf,
        tick_labels=[s for _, s, _ in labels_map],
        patch_artist=True,
        medianprops={"color": PALETTE["navy"], "linewidth": 2.0},
    )
    for patch, (_, _, col) in zip(bp["boxes"], labels_map):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[0].set_ylabel("Top-1 Softmax Routing Confidence")
    axes[0].set_ylim(0.10, 1.02)
    axes[0].set_title("A. Confidence Drop Differentiates Concept vs. Covariate Drift")

    axes[1].hist(lat_arr, bins=18, color=PALETTE["teal"], edgecolor="white", alpha=0.85)
    p50, p95 = np.percentile(lat_arr, [50, 95])
    axes[1].axvline(p50, color=PALETTE["navy"], linestyle="-", linewidth=2.0, label=f"p50 = {p50:.2f} ms")
    axes[1].axvline(p95, color=PALETTE["vermilion"], linestyle="--", linewidth=2.0, label=f"p95 = {p95:.2f} ms")
    axes[1].set_xlabel("FastAPI /predict End-to-End Latency (ms, N=100)")
    axes[1].set_ylabel("Request Count")
    axes[1].set_title("B. Live FastAPI Service Latency Distribution")
    axes[1].legend(loc="upper right", fontsize=8.6)

    fig.suptitle("Figure 2. Concept-Drift Confidence Degradation & Serving Latency Benchmark", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage4_confidence_and_latency.png", close=close)
    return fig


if __name__ == "__main__":
    run_drift_and_mlflow()
