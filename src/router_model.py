"""Lightweight versioned router artifacts (v0 baseline & v1 fair mitigated) for FastAPI & CI.

Zero PyTorch / SentenceTransformer runtime dependency at inference time: serves fast
deterministic predictions from either 384D embeddings or multilingual char/word TF-IDF,
with Stage 3 train-fitted language centering applied transparently in v1.

Usage:
    python -m src.router_model
"""

from __future__ import annotations

import os
from typing import Any

import joblib
import numpy as np
from scipy.stats import ks_2samp
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import normalize

from src.config import MODELS_DIR, SEED, ensure_dirs, set_seed, sha256_file

LANG_ORDER: list[str] = ["en", "ru", "kk", "de"]
URGENT_TOPICS: set[str] = {"health", "politics"}
V0_PATH = MODELS_DIR / "router_v0_baseline.joblib"
V1_PATH = MODELS_DIR / "router_v1.joblib"
PSI_MONITOR: float = 0.10
PSI_ALERT: float = 0.25


def compute_psi(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference decile edges with smoothing."""
    r = np.asarray(ref, dtype=np.float64)
    c = np.asarray(cur, dtype=np.float64)
    edges = np.quantile(r, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.linspace(float(min(r.min(), c.min())), float(max(r.max(), c.max())) + 1e-6, bins + 1)
    edges[0] = -np.inf
    edges[-1] = np.inf

    r_cnt, _ = np.histogram(r, bins=edges)
    c_cnt, _ = np.histogram(c, bins=edges)
    r_pct = np.clip(r_cnt / max(len(r), 1), 1e-6, 1.0)
    c_pct = np.clip(c_cnt / max(len(c), 1), 1e-6, 1.0)
    r_pct = r_pct / r_pct.sum()
    c_pct = c_pct / c_pct.sum()
    return float(np.sum((c_pct - r_pct) * np.log(c_pct / r_pct)))


def psi_status(psi_val: float) -> str:
    """Return operational PSI threshold tier."""
    if psi_val >= PSI_ALERT:
        return "ALERT"
    if psi_val >= PSI_MONITOR:
        return "MONITOR"
    return "OK"


def compute_ks_drift(ref: np.ndarray, cur: np.ndarray) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic and p-value."""
    res = ks_2samp(np.asarray(ref, dtype=np.float64), np.asarray(cur, dtype=np.float64))
    return float(res.statistic), float(res.pvalue)


def compute_categorical_psi(ref_counts: dict[str, int], cur_counts: dict[str, int]) -> float:
    """Categorical PSI across 4 language proportions."""
    tot_r = max(sum(ref_counts.values()), 1)
    tot_c = max(sum(cur_counts.values()), 1)
    psi = 0.0
    for k in LANG_ORDER:
        p = max(ref_counts.get(k, 0) / tot_r, 1e-6)
        q = max(cur_counts.get(k, 0) / tot_c, 1e-6)
        psi += (q - p) * np.log(q / p)
    return float(psi)


def detect_script(text: str) -> str:
    """Detect whether input text uses Latin, Cyrillic, or Mixed characters."""
    has_cyr = any("\u0400" <= ch <= "\u04ff" for ch in text)
    has_lat = any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in text)
    if has_cyr and has_lat:
        return "Mixed"
    if has_cyr:
        return "Cyrillic"
    return "Latin"


def compute_non_ascii_ratio(text: str) -> float:
    """Fraction of non-ASCII codepoints (monitored as script/language proxy feature)."""
    if not text:
        return 0.0
    return float(sum(1 for ch in text if ord(ch) > 127) / len(text))


class VoicesRouter:
    """Inference wrapper over versioned joblib router bundles (v0 baseline or v1 fair)."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle
        self.version: str = str(bundle["version"])
        self.topic_names: list[str] = list(bundle["topic_names"])
        self.urgent_topics: set[str] = set(bundle["urgent_topics"])
        self.centering_alpha: float = float(bundle["centering_alpha"])
        self.embed_clf: LogisticRegression = bundle["embed_clf"]
        self.tfidf_pipeline: Pipeline = bundle["tfidf_pipeline"]
        self.lang_vec: TfidfVectorizer = bundle["lang_vec"]
        self.lang_clf: LogisticRegression = bundle["lang_clf"]
        self.lang_centroids: dict[str, np.ndarray] = bundle["lang_centroids"]
        self.pca_ref: PCA = bundle["pca_ref"]
        self.ref_stats: dict[str, Any] = bundle["ref_stats"]

    def detect_language(self, text: str, lang_hint: str | None = None) -> str:
        """Return inferred language code without requiring explicit protected metadata."""
        if lang_hint in self.lang_centroids:
            return lang_hint
        return str(self.lang_clf.predict(self.lang_vec.transform([text]))[0])

    def center_embeddings(self, X: np.ndarray, langs: list[str] | np.ndarray) -> np.ndarray:
        """Apply Stage 3 train-fitted language centering when enabled (v1)."""
        X_norm = normalize(np.asarray(X, dtype=np.float32), norm="l2").astype(np.float32)
        if self.centering_alpha <= 0.0:
            return X_norm
        offsets = np.vstack([self.lang_centroids[str(lg)] for lg in langs]).astype(np.float32)
        return normalize(X_norm - self.centering_alpha * offsets, norm="l2").astype(np.float32)

    def predict_embedding(
        self,
        embedding: list[float] | np.ndarray,
        lang_hint: str | None = None,
    ) -> dict[str, Any]:
        """Predict topic probabilities & priority queue from a single 384D embedding vector."""
        vec = np.asarray(embedding, dtype=np.float32).reshape(1, -1)
        if vec.shape != (1, 384):
            raise ValueError(f"Expected 384D embedding, got {vec.shape}")
        if self.centering_alpha > 0.0:
            # Infer nearest centroid via raw dot similarity when only vector (no text) is supplied
            lg = lang_hint if lang_hint in self.lang_centroids else max(
                self.lang_centroids,
                key=lambda k: float(np.dot(normalize(vec, norm="l2")[0], self.lang_centroids[k])),
            )
            vec_in = self.center_embeddings(vec, [lg])
        else:
            vec_in = normalize(vec, norm="l2").astype(np.float32)

        probs = self.embed_clf.predict_proba(vec_in)[0]
        top_idx = int(np.argmax(probs))
        pred_topic = self.topic_names[top_idx]
        return {
            "predicted_topic": pred_topic,
            "confidence": round(float(probs[top_idx]), 4),
            "probabilities": {t: round(float(p), 4) for t, p in zip(self.topic_names, probs)},
            "priority_queue": "urgent" if pred_topic in self.urgent_topics else "standard",
            "detected_script": "Vector",
            "inference_mode": "embedding",
            "model_version": self.version,
        }

    def predict_text(
        self,
        text: str,
        lang_hint: str | None = None,
    ) -> dict[str, Any]:
        """Predict topic probabilities & priority queue from raw text (TF-IDF fast path)."""
        probs = self.tfidf_pipeline.predict_proba([text])[0]
        top_idx = int(np.argmax(probs))
        pred_topic = self.topic_names[top_idx]
        _ = self.detect_language(text, lang_hint=lang_hint)
        return {
            "predicted_topic": pred_topic,
            "confidence": round(float(probs[top_idx]), 4),
            "probabilities": {t: round(float(p), 4) for t, p in zip(self.topic_names, probs)},
            "priority_queue": "urgent" if pred_topic in self.urgent_topics else "standard",
            "detected_script": detect_script(text),
            "inference_mode": "text_tfidf",
            "model_version": self.version,
        }


def load_router(version: str | None = None) -> VoicesRouter:
    """Load requested model version ('v1' default or 'v0' baseline for rollback)."""
    ver = (version or os.getenv("MODEL_VERSION", "v1")).strip().lower()
    path = V0_PATH if ver in {"v0", "v0.9", "baseline", "raw"} else V1_PATH
    if not path.exists():
        raise FileNotFoundError(f"Router artifact missing at {path}. Run `python -m src.router_model` first.")
    bundle = joblib.load(path)
    return VoicesRouter(bundle)


def _train_tfidf_router(texts: list[str], y: np.ndarray, sample_weight: np.ndarray) -> Pipeline:
    """Train lean multilingual word + char_wb TF-IDF classifier for zero-Torch API text inference."""
    feats = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), max_features=6000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=9000, sublinear_tf=True)),
        ]
    )
    pipe = Pipeline(
        [
            ("feats", feats),
            ("clf", LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED)),
        ]
    )
    pipe.fit(texts, y, clf__sample_weight=sample_weight)
    return pipe


def build_router_artifacts() -> dict[str, Any]:
    """Build and persist router_v0_baseline.joblib & router_v1.joblib strictly from train split."""
    from src.stage2_generative import load_splits

    ensure_dirs()
    set_seed(SEED)
    splits = load_splits()
    df = splits["df"]
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]

    X_tr, y_tr = splits["X_train"], splits["y_train"]
    X_va = splits["X_val"]
    X_te, y_te = splits["X_test"], splits["y_test"]

    texts_tr = df.iloc[tr]["text"].tolist()
    texts_te = df.iloc[te]["text"].tolist()
    langs_tr = df.iloc[tr]["lang_code"].to_numpy()
    langs_va = df.iloc[va]["lang_code"].to_numpy()
    langs_te = df.iloc[te]["lang_code"].to_numpy()

    # Zero-leakage character n-gram language detector + train centroids
    lang_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=3000)
    lang_clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(
        lang_vec.fit_transform(texts_tr), langs_tr
    )
    lang_centroids = {lg: X_tr[langs_tr == lg].mean(axis=0, keepdims=False).astype(np.float32) for lg in LANG_ORDER}

    # Pre-fit PCA(5) on validation reference embeddings for Stage 4 PSI/KS drift checks
    pca_ref = PCA(n_components=5, random_state=SEED).fit(X_tr)
    ref_pc_val = pca_ref.transform(X_va).astype(np.float32)
    ref_non_ascii_val = df.iloc[va]["non_ascii_ratio"].to_numpy(dtype=np.float32)
    ref_wc_val = df.iloc[va]["word_count"].to_numpy(dtype=np.float32)

    results: dict[str, Any] = {}
    configs = [
        ("v0.9-raw-baseline", V0_PATH, 0.0, 1.0),
        ("v1.0-fair-mitigated", V1_PATH, 1.0, 4.0),
    ]

    for ver_name, out_path, alpha, w_kk in configs:
        if alpha > 0.0:
            off_tr = np.vstack([lang_centroids[str(lg)] for lg in langs_tr]).astype(np.float32)
            off_te = np.vstack([lang_centroids[str(lg)] for lg in lang_clf.predict(lang_vec.transform(texts_te))]).astype(np.float32)
            X_tr_use = normalize(X_tr - alpha * off_tr, norm="l2").astype(np.float32)
            X_te_use = normalize(X_te - alpha * off_te, norm="l2").astype(np.float32)
        else:
            X_tr_use, X_te_use = X_tr, X_te

        sw = np.where(langs_tr == "kk", w_kk, 1.0)
        embed_clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(X_tr_use, y_tr, sample_weight=sw)
        tfidf_pipe = _train_tfidf_router(texts_tr, y_tr, sw)

        probs_val = embed_clf.predict_proba(
            normalize(
                X_va - alpha * np.vstack([lang_centroids[str(lg)] for lg in langs_va]).astype(np.float32),
                norm="l2",
            )
            if alpha > 0.0
            else X_va
        )
        ref_conf_val = np.max(probs_val, axis=1).astype(np.float32)

        pred_emb_te = embed_clf.predict(X_te_use)
        pred_tfidf_te = tfidf_pipe.predict(texts_te)
        kk_m = langs_te == "kk"

        bundle = {
            "version": ver_name,
            "topic_names": splits["topic_names"],
            "urgent_topics": sorted(URGENT_TOPICS),
            "centering_alpha": alpha,
            "w_kk": w_kk,
            "embed_clf": embed_clf,
            "tfidf_pipeline": tfidf_pipe,
            "lang_vec": lang_vec,
            "lang_clf": lang_clf,
            "lang_centroids": lang_centroids,
            "pca_ref": pca_ref,
            "ref_stats": {
                "val_n": int(len(X_va)),
                "pc_scores_5d": ref_pc_val,
                "non_ascii_ratio": ref_non_ascii_val,
                "word_count": ref_wc_val,
                "conf_top1": ref_conf_val,
                "lang_counts": {lg: int(np.sum(langs_va == lg)) for lg in LANG_ORDER},
            },
        }
        joblib.dump(bundle, out_path, compress=3)
        results[ver_name] = {
            "path": str(out_path.name),
            "size_mb": round(out_path.stat().st_size / 1e6, 3),
            "sha256": sha256_file(out_path),
            "embed_test_acc": round(float(accuracy_score(y_te, pred_emb_te)), 4),
            "embed_test_f1": round(float(f1_score(y_te, pred_emb_te, average="macro")), 4),
            "embed_kk_f1": round(float(f1_score(y_te[kk_m], pred_emb_te[kk_m], average="macro")), 4),
            "tfidf_test_acc": round(float(accuracy_score(y_te, pred_tfidf_te)), 4),
            "tfidf_test_f1": round(float(f1_score(y_te, pred_tfidf_te, average="macro")), 4),
        }
        print(f"Built {out_path.name} ({results[ver_name]['size_mb']} MB): {results[ver_name]}")

    return results


if __name__ == "__main__":
    build_router_artifacts()
