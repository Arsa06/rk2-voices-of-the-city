"""Stage 1: Unsupervised Learning — Clustering, Dimensionality Reduction, Stability & Null Trap.

Implements all Stage 1 requirements for Voices of the City with mean +/- std over
5 deterministic seeds where randomness applies:
    1. EDA & Cosine similarity structure across language/topic pairs.
    2. Dimensionality reduction comparison: PCA (15D/2D) vs. UMAP (15D/2D).
    3. Cluster-count selection (k = 2..12) via 4 criteria + external NMI/ARI audits.
    4. Clustering algorithm comparison: K-Means, Agglomerative (Ward), and DBSCAN sweep.
    5. Language-centering ablation testing evidence FOR and AGAINST the project thesis.
    6. Stability over 20 bootstrap resamples (Adjusted Rand Index).
    7. Plain-language cluster profiles with top terms & centroid exemplars.
    8. Null-model trap showing when visually crisp UMAP clusters and high Silhouette lie.

Usage:
    python -m src.stage1_unsupervised
"""

from __future__ import annotations

import json
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.preprocessing import normalize

from src.config import (
    BOOTSTRAP_RUNS,
    DATASET_CSV,
    EMBEDDINGS_NPY,
    LANG_COLORS,
    OKABE_CYCLE,
    PALETTE,
    RES_DIR,
    SEED,
    SEEDS_5,
    STAGE1_METRICS_JSON,
    apply_style,
    ensure_dirs,
    save_fig,
    set_seed,
)

# Combined English, German, Russian, and Kazakh function words so cluster TF-IDF
# profiles surface domain/topic keywords instead of frequent stopwords.
MULTILINGUAL_STOPWORDS: list[str] = sorted(
    set(ENGLISH_STOP_WORDS)
    | {
        # German
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einem", "einen", "einer",
        "und", "oder", "aber", "von", "mit", "auf", "für", "ist", "sind", "war", "waren",
        "wird", "werden", "wurde", "wurden", "hat", "haben", "hatte", "sich", "sie", "wir",
        "ihr", "ihm", "ihn", "auch", "als", "wie", "aus", "bei", "nach", "über", "unter",
        "vor", "durch", "dass", "nicht", "noch", "nur", "zum", "zur", "bis", "kann",
        "können", "mehr", "sehr", "viele", "diese", "dieser", "dieses", "seine", "ihrer",
        "ihre", "zwischen", "während", "eines", "dies", "man", "muss", "müssen",
        # Russian
        "что", "это", "как", "так", "его", "она", "они", "оно", "для", "или", "при", "все",
        "всё", "уже", "был", "была", "были", "быть", "этот", "эта", "эти", "того", "тем",
        "том", "тот", "чем", "чего", "где", "когда", "чтобы", "если", "также", "более",
        "между", "после", "перед", "через", "можно", "только", "около", "даже", "очень",
        "однако", "которые", "который", "которая", "которого", "которых", "время", "года",
        "году", "лет", "них", "ним", "нее", "неё", "под", "над", "без", "про", "ему", "ими",
        "своей", "свой", "своих", "таким", "образом",
        # Kazakh
        "және", "бұл", "немесе", "үшін", "мүмкін", "мен", "бен", "пен", "деп", "деген",
        "олар", "оны", "оның", "оған", "бар", "бір", "болып", "болды", "болады", "туралы",
        "бірақ", "егер", "кейін", "дейін", "арқылы", "сонымен", "қатар", "басқа", "көп",
        "көптеген", "өте", "ғана", "осы", "сол", "қалай", "қайда", "қашан", "емес",
        "болуы", "болу", "ретінде", "кезде", "кезінде", "ішінде", "бойынша", "жалпы",
        "кейбір", "әрбір", "бірге", "олардың", "екенін", "бірі", "алады",
    }
)


def _precomputed_dist(Z: np.ndarray, metric: str) -> np.ndarray:
    """Compute non-negative zero-diagonal pairwise distance matrix for fast Silhouette."""
    D = pairwise_distances(Z, metric=metric)
    np.maximum(D, 0.0, out=D)
    np.fill_diagonal(D, 0.0)
    return D


def load_data_and_embeddings() -> tuple[pd.DataFrame, np.ndarray]:
    """Load processed multilingual corpus and normalized 384-d embeddings."""
    if not DATASET_CSV.exists() or not EMBEDDINGS_NPY.exists():
        raise FileNotFoundError("Run `python -m src.data_prep` first to generate corpus and embeddings.")
    df = pd.read_csv(DATASET_CSV)
    X = np.load(EMBEDDINGS_NPY).astype(np.float32)
    if len(df) != len(X):
        raise ValueError(f"Row mismatch: csv={len(df)} vs embeddings={len(X)}")
    X = normalize(X, norm="l2").astype(np.float32)
    return df, X


def language_center_embeddings(df: pd.DataFrame, X: np.ndarray) -> np.ndarray:
    """Subtract each language's centroid mean and re-normalize to remove script/language offset."""
    X_c = X.copy()
    for lang in df["lang_code"].unique():
        mask = (df["lang_code"] == lang).to_numpy()
        X_c[mask] = X_c[mask] - X_c[mask].mean(axis=0, keepdims=True)
    return normalize(X_c, norm="l2").astype(np.float32)


def compute_cosine_structure(df: pd.DataFrame, X_raw: np.ndarray, X_centered: np.ndarray) -> pd.DataFrame:
    """Summarize pairwise cosine similarities by language & topic matching status."""
    langs = df["lang_code"].to_numpy()
    topics = df["topic"].to_numpy()
    pgroups = df["parallel_group"].to_numpy()
    n = len(df)
    tri_i, tri_j = np.triu_indices(n, k=1)

    same_lang = langs[tri_i] == langs[tri_j]
    same_topic = topics[tri_i] == topics[tri_j]
    same_parallel = pgroups[tri_i] == pgroups[tri_j]

    categories = {
        "Diff Lang | Exact Translation": (~same_lang) & same_parallel,
        "Same Lang | Same Topic": same_lang & same_topic,
        "Diff Lang | Same Topic (Non-Parallel)": (~same_lang) & same_topic & (~same_parallel),
        "Same Lang | Diff Topic": same_lang & (~same_topic),
        "Diff Lang | Diff Topic": (~same_lang) & (~same_topic),
    }

    cos_raw = X_raw @ X_raw.T
    cos_cnt = X_centered @ X_centered.T
    raw_vals = cos_raw[tri_i, tri_j]
    cnt_vals = cos_cnt[tri_i, tri_j]

    rows = []
    for name, mask in categories.items():
        rv = raw_vals[mask]
        cv = cnt_vals[mask]
        rows.append(
            {
                "pair_type": name,
                "pair_count": int(mask.sum()),
                "raw_cos_mean": round(float(rv.mean()), 4),
                "raw_cos_std": round(float(rv.std()), 4),
                "centered_cos_mean": round(float(cv.mean()), 4),
                "centered_cos_std": round(float(cv.std()), 4),
            }
        )
    return pd.DataFrame(rows)


def _umap_transform(
    X: np.ndarray,
    n_components: int,
    seed: int,
    metric: str = "cosine",
    n_epochs: int | None = None,
) -> np.ndarray:
    """Deterministic UMAP helper avoiding n_jobs and layout compatibility warnings."""
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.10 if n_components > 2 else 0.15,
        metric=metric,
        n_epochs=n_epochs,
        random_state=seed,
        n_jobs=1,
        compatibility_layout=True,
    )
    return reducer.fit_transform(X)


def evaluate_k_sweep(
    df: pd.DataFrame,
    X_pca15: np.ndarray,
    X_raw: np.ndarray,
    umap15_raw_by_seed: dict[int, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Evaluate k = 2..12 across 4 internal criteria + topic/language NMI over SEEDS_5."""
    y_topic = df["topic_id"].to_numpy()
    y_lang = pd.Categorical(df["lang_code"]).codes

    umap15_spaces = (
        umap15_raw_by_seed
        if umap15_raw_by_seed is not None
        else {s: _umap_transform(X_raw, n_components=15, seed=s) for s in SEEDS_5}
    )
    D_pca15 = _precomputed_dist(X_pca15, "cosine")
    D_umap_by_seed = {s: _precomputed_dist(umap15_spaces[s], "euclidean") for s in SEEDS_5}

    rows = []
    for k in range(2, 13):
        metrics_pca = {m: [] for m in ("sil", "ch", "db", "inertia", "nmi_topic", "nmi_lang", "ari_topic")}
        metrics_umap = {m: [] for m in ("sil", "ch", "db", "inertia", "nmi_topic", "nmi_lang", "ari_topic")}
        for s in SEEDS_5:
            km_p = KMeans(n_clusters=k, n_init=10, random_state=s)
            lp = km_p.fit_predict(X_pca15)
            metrics_pca["sil"].append(silhouette_score(D_pca15, lp, metric="precomputed"))
            metrics_pca["ch"].append(calinski_harabasz_score(X_pca15, lp))
            metrics_pca["db"].append(davies_bouldin_score(X_pca15, lp))
            metrics_pca["inertia"].append(km_p.inertia_)
            metrics_pca["nmi_topic"].append(normalized_mutual_info_score(y_topic, lp))
            metrics_pca["nmi_lang"].append(normalized_mutual_info_score(y_lang, lp))
            metrics_pca["ari_topic"].append(adjusted_rand_score(y_topic, lp))

            Xu = umap15_spaces[s]
            km_u = KMeans(n_clusters=k, n_init=10, random_state=s)
            lu = km_u.fit_predict(Xu)
            metrics_umap["sil"].append(silhouette_score(D_umap_by_seed[s], lu, metric="precomputed"))
            metrics_umap["ch"].append(calinski_harabasz_score(Xu, lu))
            metrics_umap["db"].append(davies_bouldin_score(Xu, lu))
            metrics_umap["inertia"].append(km_u.inertia_)
            metrics_umap["nmi_topic"].append(normalized_mutual_info_score(y_topic, lu))
            metrics_umap["nmi_lang"].append(normalized_mutual_info_score(y_lang, lu))
            metrics_umap["ari_topic"].append(adjusted_rand_score(y_topic, lu))

        row: dict[str, Any] = {"k": k}
        for prefix, store in (("pca15", metrics_pca), ("umap15", metrics_umap)):
            for m, vals in store.items():
                arr = np.asarray(vals, dtype=float)
                row[f"{prefix}_{m}_mean"] = round(float(arr.mean()), 4)
                row[f"{prefix}_{m}_std"] = round(float(arr.std()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_methods_and_centering(
    df: pd.DataFrame,
    X_raw: np.ndarray,
    X_centered: np.ndarray,
    pca15_raw: np.ndarray,
    pca15_cnt: np.ndarray,
    umap_raw_by_seed: dict[int, np.ndarray] | None = None,
    umap_cnt_by_seed: dict[int, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare K-Means, Agglomerative, and DBSCAN across Raw vs Language-Centered spaces."""
    y_topic = df["topic_id"].to_numpy()
    y_lang = pd.Categorical(df["lang_code"]).codes

    if umap_raw_by_seed is None:
        umap_raw_by_seed = {s: _umap_transform(X_raw, n_components=15, seed=s) for s in SEEDS_5}
    if umap_cnt_by_seed is None:
        umap_cnt_by_seed = {s: _umap_transform(X_centered, n_components=15, seed=s) for s in SEEDS_5}

    D_pca_raw = _precomputed_dist(pca15_raw, "cosine")
    D_pca_cnt = _precomputed_dist(pca15_cnt, "cosine")
    D_umap_raw = {s: _precomputed_dist(umap_raw_by_seed[s], "euclidean") for s in SEEDS_5}
    D_umap_cnt = {s: _precomputed_dist(umap_cnt_by_seed[s], "euclidean") for s in SEEDS_5}

    method_rows = []
    configs = [
        ("Raw | PCA-15 + KMeans (k=7)", "raw", "pca", "kmeans", 7),
        ("Raw | UMAP-15 + KMeans (k=7)", "raw", "umap", "kmeans", 7),
        ("Raw | PCA-15 + Agglomerative (k=7)", "raw", "pca", "agg", 7),
        ("Raw | UMAP-15 + Agglomerative (k=7)", "raw", "umap", "agg", 7),
        ("Raw | UMAP-15 + KMeans (k=4 langs)", "raw", "umap", "kmeans", 4),
        ("Lang-Centered | PCA-15 + KMeans (k=7)", "centered", "pca", "kmeans", 7),
        ("Lang-Centered | UMAP-15 + KMeans (k=7)", "centered", "umap", "kmeans", 7),
        ("Lang-Centered | PCA-15 + Agglomerative (k=7)", "centered", "pca", "agg", 7),
        ("Lang-Centered | UMAP-15 + Agglomerative (k=7)", "centered", "umap", "agg", 7),
    ]

    for label, space, red, algo, k in configs:
        sils, nmi_t, ari_t, nmi_l, ari_l = [], [], [], [], []
        for s in SEEDS_5:
            if space == "raw":
                Z = pca15_raw if red == "pca" else umap_raw_by_seed[s]
                D_sil = D_pca_raw if red == "pca" else D_umap_raw[s]
            else:
                Z = pca15_cnt if red == "pca" else umap_cnt_by_seed[s]
                D_sil = D_pca_cnt if red == "pca" else D_umap_cnt[s]

            if algo == "kmeans":
                lbls = KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(Z)
            else:
                lbls = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)

            sils.append(silhouette_score(D_sil, lbls, metric="precomputed"))
            nmi_t.append(normalized_mutual_info_score(y_topic, lbls))
            ari_t.append(adjusted_rand_score(y_topic, lbls))
            nmi_l.append(normalized_mutual_info_score(y_lang, lbls))
            ari_l.append(adjusted_rand_score(y_lang, lbls))

        method_rows.append(
            {
                "pipeline": label,
                "space": space,
                "k": k,
                "silhouette_mean": round(float(np.mean(sils)), 4),
                "silhouette_std": round(float(np.std(sils)), 4),
                "nmi_topic_mean": round(float(np.mean(nmi_t)), 4),
                "nmi_topic_std": round(float(np.std(nmi_t)), 4),
                "ari_topic_mean": round(float(np.mean(ari_t)), 4),
                "ari_topic_std": round(float(np.std(ari_t)), 4),
                "nmi_lang_mean": round(float(np.mean(nmi_l)), 4),
                "nmi_lang_std": round(float(np.std(nmi_l)), 4),
                "ari_lang_mean": round(float(np.mean(ari_l)), 4),
            }
        )

    # Diagnostic 3rd algorithm: DBSCAN sweep on Raw & Centered cosine spaces
    db_rows = []
    for space_name, X_mat in (("Raw-384D", X_raw), ("Lang-Centered-384D", X_centered)):
        for eps in (0.20, 0.30, 0.40, 0.50, 0.60):
            lbls = DBSCAN(eps=eps, min_samples=10, metric="cosine").fit_predict(X_mat)
            n_clusters = len(set(lbls) - {-1})
            noise_pct = float((lbls == -1).mean() * 100.0)
            valid = lbls != -1
            nmi_t = normalized_mutual_info_score(y_topic[valid], lbls[valid]) if valid.sum() > 10 and n_clusters > 1 else 0.0
            db_rows.append(
                {
                    "space": space_name,
                    "eps_cosine": eps,
                    "n_clusters": int(n_clusters),
                    "noise_pct": round(noise_pct, 2),
                    "nmi_topic_non_noise": round(float(nmi_t), 4),
                }
            )

    return pd.DataFrame(method_rows), pd.DataFrame(db_rows)


def evaluate_bootstrap_stability(
    X_raw: np.ndarray,
    pca15_raw: np.ndarray,
    umap15_raw: np.ndarray,
    k: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Adjusted Rand Index across 20 bootstrap resamples for 4 pipelines."""
    n = len(X_raw)
    ref_labels = {
        "PCA-15 + KMeans": KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(pca15_raw),
        "PCA-15 + Agglomerative": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(pca15_raw),
        "UMAP-15 + KMeans": KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(umap15_raw),
        "UMAP-15 + Agglomerative": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(umap15_raw),
    }

    # Pre-project to 50D PCA once so 20 bootstrap UMAP refits remain fast & reproducible
    pca50_raw = PCA(n_components=50, random_state=SEED).fit_transform(X_raw).astype(np.float32)

    rng = np.random.default_rng(SEED)
    raw_aris: dict[str, list[float]] = {name: [] for name in ref_labels}
    boot_records = []

    for b in range(BOOTSTRAP_RUNS):
        boot_idx = rng.integers(0, n, size=n)
        uniq_idx = np.unique(boot_idx)

        Z_pca = normalize(PCA(n_components=15, random_state=SEED + b).fit_transform(X_raw[uniq_idx]), norm="l2")
        Z_umap = _umap_transform(pca50_raw[uniq_idx], n_components=15, seed=SEED + b + 1, n_epochs=150)

        preds = {
            "PCA-15 + KMeans": KMeans(n_clusters=k, n_init=10, random_state=SEED + b).fit_predict(Z_pca),
            "PCA-15 + Agglomerative": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z_pca),
            "UMAP-15 + KMeans": KMeans(n_clusters=k, n_init=10, random_state=SEED + b).fit_predict(Z_umap),
            "UMAP-15 + Agglomerative": AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z_umap),
        }
        for name, plbl in preds.items():
            ari = float(adjusted_rand_score(ref_labels[name][uniq_idx], plbl))
            raw_aris[name].append(ari)
            boot_records.append({"bootstrap_id": b + 1, "pipeline": name, "unique_n": int(len(uniq_idx)), "ari": round(ari, 4)})

    summary_rows = [
        {
            "pipeline": name,
            "bootstrap_runs": BOOTSTRAP_RUNS,
            "ari_mean": round(float(np.mean(vals)), 4),
            "ari_std": round(float(np.std(vals)), 4),
            "ari_min": round(float(np.min(vals)), 4),
            "ari_max": round(float(np.max(vals)), 4),
        }
        for name, vals in raw_aris.items()
    ]
    return pd.DataFrame(summary_rows), pd.DataFrame(boot_records)


def build_cluster_profiles(
    df: pd.DataFrame,
    X_space: np.ndarray,
    labels: np.ndarray,
    regime_name: str,
) -> pd.DataFrame:
    """Create plain-language profiles with dominant language/topic, distinctive TF-IDF terms & exemplars."""
    vec = TfidfVectorizer(
        max_features=3000,
        min_df=2,
        stop_words=MULTILINGUAL_STOPWORDS,
        token_pattern=r"(?u)\b[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]{3,}\b",
    )
    tfidf_mat = vec.fit_transform(df["text"])
    terms = np.array(vec.get_feature_names_out())
    global_mean = np.asarray(tfidf_mat.mean(axis=0)).ravel()

    rows = []
    for cid in sorted(np.unique(labels)):
        mask = labels == cid
        sub = df[mask]
        mean_tfidf = np.asarray(tfidf_mat[mask].mean(axis=0)).ravel()
        lift = mean_tfidf - global_mean
        top_terms = ", ".join(terms[np.argsort(lift)[::-1][:5]])

        centroid = X_space[mask].mean(axis=0, keepdims=True)
        dists = np.linalg.norm(X_space[mask] - centroid, axis=1)
        nearest_idx = np.argsort(dists)[:2]
        exemplars = " | ".join(
            f"[{sub.iloc[i]['lang_code']}/{sub.iloc[i]['topic']}] {sub.iloc[i]['text'][:95]}"
            for i in nearest_idx
        )

        dom_lang = sub["lang_code"].value_counts().idxmax()
        dom_lang_pct = sub["lang_code"].value_counts().iloc[0] / len(sub) * 100.0
        dom_topic = sub["topic"].value_counts().idxmax()
        dom_topic_pct = sub["topic"].value_counts().iloc[0] / len(sub) * 100.0

        rows.append(
            {
                "regime": regime_name,
                "cluster_id": int(cid),
                "size": int(mask.sum()),
                "share_pct": round(float(mask.sum() / len(df) * 100.0), 1),
                "dominant_lang": f"{dom_lang} ({dom_lang_pct:.1f}%)",
                "dominant_topic": f"{dom_topic} ({dom_topic_pct:.1f}%)",
                "mean_words": round(float(sub["word_count"].mean()), 1),
                "top_terms": top_terms,
                "centroid_exemplars": exemplars,
            }
        )
    return pd.DataFrame(rows)


def run_null_model_trap(
    X_raw: np.ndarray,
    pca15_real: np.ndarray,
    k: int = 7,
    umap2_real: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare real embeddings against Permuted & Spherical-Gaussian Nulls under PCA-15 vs UMAP-2D."""
    rng = np.random.default_rng(SEED)
    n, d = X_raw.shape

    # Null 1: column-wise feature permutation (destroys all multi-feature structure, preserves marginal dims)
    X_perm = X_raw.copy()
    for col in range(d):
        X_perm[:, col] = rng.permutation(X_perm[:, col])
    X_perm = normalize(X_perm, norm="l2").astype(np.float32)

    # Null 2: isotropic spherical Gaussian noise
    X_gauss = normalize(rng.normal(0.0, 1.0, size=(n, d)), norm="l2").astype(np.float32)

    pca15_perm = normalize(PCA(n_components=15, random_state=SEED).fit_transform(X_perm), norm="l2")
    pca15_gauss = normalize(PCA(n_components=15, random_state=SEED).fit_transform(X_gauss), norm="l2")

    datasets_map = [
        ("Real Multilingual Embeddings", X_raw, pca15_real),
        ("Null 1: Feature-Permuted", X_perm, pca15_perm),
        ("Null 2: Spherical Gaussian Noise", X_gauss, pca15_gauss),
    ]

    rows = []
    viz_cache: dict[str, Any] = {}
    for title, X_full, X_p15 in datasets_map:
        sils_p15, sils_u2, aris_p15 = [], [], []
        u2_first, lbl_u2_first = None, None
        D_p15 = _precomputed_dist(X_p15, "cosine")
        for idx, s in enumerate(SEEDS_5):
            lbl_p15 = KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X_p15)
            sils_p15.append(silhouette_score(D_p15, lbl_p15, metric="precomputed"))

            if umap2_real is not None and title == "Real Multilingual Embeddings" and idx == 0:
                Xu2 = umap2_real
            else:
                Xu2 = _umap_transform(X_full, n_components=2, seed=s, n_epochs=150)
            lbl_u2 = KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(Xu2)
            sils_u2.append(silhouette_score(Xu2, lbl_u2, metric="euclidean"))
            if idx == 0:
                u2_first, lbl_u2_first = Xu2, lbl_u2

            # Stability check on 80% subsample against full clustering
            sub_idx = np.sort(rng.choice(n, size=int(0.8 * n), replace=False))
            lbl_sub = KMeans(n_clusters=k, n_init=10, random_state=s + 100).fit_predict(X_p15[sub_idx])
            aris_p15.append(adjusted_rand_score(lbl_p15[sub_idx], lbl_sub))

        rows.append(
            {
                "dataset": title,
                "pca15_cos_sil_mean": round(float(np.mean(sils_p15)), 4),
                "pca15_cos_sil_std": round(float(np.std(sils_p15)), 4),
                "umap2d_sil_mean": round(float(np.mean(sils_u2)), 4),
                "umap2d_sil_std": round(float(np.std(sils_u2)), 4),
                "subsample_ari_mean": round(float(np.mean(aris_p15)), 4),
                "subsample_ari_std": round(float(np.std(aris_p15)), 4),
            }
        )
        viz_cache[title] = (u2_first, lbl_u2_first)

    return pd.DataFrame(rows), viz_cache


def plot_eda_cosine(df: pd.DataFrame, cos_df: pd.DataFrame, close: bool = True) -> plt.Figure:
    """Plot corpus word-count spread and pairwise cosine similarity structure."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    lang_order = ["en", "ru", "kk", "de"]
    data_wc = [df.loc[df["lang_code"] == lg, "word_count"].to_numpy() for lg in lang_order]
    bp = axes[0].boxplot(
        data_wc,
        tick_labels=[f"{lg.upper()} ({df.loc[df['lang_code']==lg, 'script'].iloc[0]})" for lg in lang_order],
        patch_artist=True,
        medianprops={"color": PALETTE["navy"], "linewidth": 2.0},
    )
    for patch, lg in zip(bp["boxes"], lang_order):
        patch.set_facecolor(LANG_COLORS[lg])
        patch.set_alpha(0.75)
    axes[0].set_title("A. Message Word-Count Distribution by Language & Script")
    axes[0].set_ylabel("Word Count per Message")

    y_pos = np.arange(len(cos_df))
    h = 0.36
    axes[1].barh(y_pos - h / 2, cos_df["raw_cos_mean"], height=h, xerr=cos_df["raw_cos_std"], color=PALETTE["vermilion"], capsize=3, label="Raw Embeddings")
    axes[1].barh(y_pos + h / 2, cos_df["centered_cos_mean"], height=h, xerr=cos_df["centered_cos_std"], color=PALETTE["teal"], capsize=3, label="Language-Centered")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(cos_df["pair_type"], fontsize=9.0)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color=PALETTE["slate"], linewidth=0.9)
    axes[1].set_xlabel("Mean Pairwise Cosine Similarity (+/- 1 SD)")
    axes[1].set_title("B. Cosine Similarity: Language Offset Shrinks Same-Lang Bias")
    axes[1].legend(loc="lower right")
    fig.suptitle("Figure 1. Multilingual Corpus EDA and Cosine Similarity Geometry", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "stage1_eda_cosine.png", close=close)
    return fig


def plot_pca_vs_umap(
    df: pd.DataFrame,
    pca2_raw: np.ndarray,
    umap2_raw: np.ndarray,
    umap2_centered: np.ndarray,
    pca_evr_cum: np.ndarray,
    close: bool = True,
) -> plt.Figure:
    """Plot 2x2 PCA vs UMAP projection colored by language vs ground-truth topic."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    lang_order = ["en", "ru", "kk", "de"]
    topics = sorted(df["topic"].unique())
    topic_palette = {t: OKABE_CYCLE[i % len(OKABE_CYCLE)] for i, t in enumerate(topics)}

    for lg in lang_order:
        m = (df["lang_code"] == lg).to_numpy()
        axes[0, 0].scatter(pca2_raw[m, 0], pca2_raw[m, 1], s=10, alpha=0.55, color=LANG_COLORS[lg], label=lg.upper())
        axes[0, 1].scatter(umap2_raw[m, 0], umap2_raw[m, 1], s=10, alpha=0.55, color=LANG_COLORS[lg], label=lg.upper())

    for tp in topics:
        m = (df["topic"] == tp).to_numpy()
        axes[1, 0].scatter(umap2_raw[m, 0], umap2_raw[m, 1], s=10, alpha=0.55, color=topic_palette[tp], label=tp)
        axes[1, 1].scatter(umap2_centered[m, 0], umap2_centered[m, 1], s=10, alpha=0.55, color=topic_palette[tp], label=tp)

    axes[0, 0].set_title(f"A. PCA-2D Colored by Language (Var={pca_evr_cum[1]*100:.1f}%)")
    axes[0, 1].set_title("B. Raw UMAP-2D by Language (Kazakh Forms Isolated Island)")
    axes[1, 0].set_title("C. Raw UMAP-2D by True Topic (Kazakh Island Mixes Topics)")
    axes[1, 1].set_title("D. Language-Centered UMAP-2D by Topic (Sharper Topic Clusters)")
    axes[0, 0].legend(markerscale=2, loc="upper right", title="Language")
    axes[0, 1].legend(markerscale=2, loc="upper right", title="Language")
    axes[1, 1].legend(markerscale=2, loc="upper right", fontsize=7.8, title="Topic")
    for ax in axes.ravel():
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
    fig.suptitle("Figure 2. Visual Test of Thesis: Language Dominates Raw Embeddings Until Centered", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig(fig, "stage1_pca_vs_umap.png", close=close)
    return fig


def plot_k_selection(k_df: pd.DataFrame, close: bool = True) -> plt.Figure:
    """Plot 4-panel k=2..12 selection curves (Silhouette, CH, DB, Language vs Topic NMI)."""
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6))
    k_vals = k_df["k"].to_numpy()
    panels = [
        (axes[0, 0], "sil", "A. Silhouette Score (Higher = Tighter Clusters)"),
        (axes[0, 1], "ch", "B. Calinski–Harabasz Index (Higher = Stronger Variance Ratio)"),
        (axes[1, 0], "db", "C. Davies–Bouldin Index (Lower = Better Separation)"),
    ]
    for ax, metric, title in panels:
        for space, col, lbl in (("pca15", PALETTE["blue"], "PCA-15 (Cosine Norm)"), ("umap15", PALETTE["vermilion"], "UMAP-15")):
            mu = k_df[f"{space}_{metric}_mean"].to_numpy()
            sd = k_df[f"{space}_{metric}_std"].to_numpy()
            ax.plot(k_vals, mu, marker="o", linewidth=2.1, color=col, label=lbl)
            ax.fill_between(k_vals, mu - sd, mu + sd, color=col, alpha=0.18)
        ax.axvline(4, color=PALETTE["green"], linestyle="--", linewidth=1.4, label="k=4 Languages")
        ax.axvline(7, color=PALETTE["navy"], linestyle=":", linewidth=1.6, label="k=7 Topics")
        ax.set_title(title)
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_xticks(k_vals)
        ax.legend(fontsize=8.2, loc="center right" if metric == "sil" else "best")

    axes[1, 1].plot(k_vals, k_df["umap15_nmi_lang_mean"], marker="s", color=PALETTE["vermilion"], linewidth=2.2, label="Raw UMAP-15: NMI vs Language")
    axes[1, 1].plot(k_vals, k_df["umap15_nmi_topic_mean"], marker="o", color=PALETTE["blue"], linewidth=2.2, label="Raw UMAP-15: NMI vs Topic")
    axes[1, 1].plot(k_vals, k_df["pca15_nmi_lang_mean"], marker="^", linestyle="--", color=PALETTE["orange"], linewidth=1.8, label="Raw PCA-15: NMI vs Language")
    axes[1, 1].plot(k_vals, k_df["pca15_nmi_topic_mean"], marker="v", linestyle="--", color=PALETTE["sky"], linewidth=1.8, label="Raw PCA-15: NMI vs Topic")
    axes[1, 1].set_title("D. Alignment With Language vs. Meaning Across k=2..12")
    axes[1, 1].set_xlabel("Number of Clusters (k)")
    axes[1, 1].set_ylabel("Normalized Mutual Information (NMI)")
    axes[1, 1].set_xticks(k_vals)
    axes[1, 1].legend(fontsize=8.2)
    fig.suptitle("Figure 3. Multi-Criteria Cluster Selection and Language-First Evidence (Mean +/- SD over 5 Seeds)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    save_fig(fig, "stage1_k_selection.png", close=close)
    return fig


def plot_stability_and_centering(methods_df: pd.DataFrame, boot_records: pd.DataFrame, close: bool = True) -> plt.Figure:
    """Plot 20-bootstrap ARI boxplot and Raw vs Language-Centered NMI ablation."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))
    pipe_order = ["PCA-15 + KMeans", "PCA-15 + Agglomerative", "UMAP-15 + KMeans", "UMAP-15 + Agglomerative"]
    ari_data = [boot_records.loc[boot_records["pipeline"] == p, "ari"].to_numpy() for p in pipe_order]
    bp = axes[0].boxplot(
        ari_data,
        tick_labels=[p.replace(" + ", "\n+ ") for p in pipe_order],
        patch_artist=True,
        medianprops={"color": PALETTE["navy"], "linewidth": 2.0},
    )
    for patch, col in zip(bp["boxes"], [PALETTE["blue"], PALETTE["sky"], PALETTE["teal"], PALETTE["green"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    axes[0].set_title("A. Clustering Stability Across 20 Bootstrap Resamples (ARI)")
    axes[0].set_ylabel("Adjusted Rand Index vs Full Fit")
    axes[0].set_ylim(0, 1.05)

    cmp_sub = methods_df[methods_df["k"] == 7].copy()
    y_idx = np.arange(len(cmp_sub))
    hh = 0.36
    axes[1].barh(y_idx - hh / 2, cmp_sub["nmi_lang_mean"], height=hh, xerr=cmp_sub["nmi_lang_std"], color=PALETTE["vermilion"], capsize=3, label="NMI with Language")
    axes[1].barh(y_idx + hh / 2, cmp_sub["nmi_topic_mean"], height=hh, xerr=cmp_sub["nmi_topic_std"], color=PALETTE["teal"], capsize=3, label="NMI with True Topic")
    axes[1].set_yticks(y_idx)
    axes[1].set_yticklabels(cmp_sub["pipeline"], fontsize=8.4)
    axes[1].invert_yaxis()
    max_x = float(
        max(
            (cmp_sub["nmi_topic_mean"] + cmp_sub["nmi_topic_std"]).max(),
            (cmp_sub["nmi_lang_mean"] + cmp_sub["nmi_lang_std"]).max(),
        )
    )
    axes[1].set_xlim(0, max_x * 1.12)
    axes[1].set_xlabel("Normalized Mutual Information (Mean +/- SD, 5 Seeds)")
    axes[1].set_title("B. Evidence For & Against Thesis (Raw vs. Language-Centered)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True)
    fig.suptitle("Figure 4. Bootstrap Stability and Language-Centering Ablation", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_fig(fig, "stage1_stability_and_centering.png", close=close)
    return fig


def plot_null_trap(null_df: pd.DataFrame, null_viz: dict[str, Any], close: bool = True) -> plt.Figure:
    """Plot Real vs Permuted & Spherical Gaussian Nulls under UMAP-2D."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6))
    for ax, (_, row) in zip(axes, null_df.iterrows()):
        title = row["dataset"]
        Xu2, lbl = null_viz[title]
        for cid in sorted(np.unique(lbl)):
            m = lbl == cid
            ax.scatter(Xu2[m, 0], Xu2[m, 1], s=8, alpha=0.55, color=OKABE_CYCLE[int(cid) % len(OKABE_CYCLE)])
        ax.set_title(
            f"{title}\nUMAP-2D Sil={row['umap2d_sil_mean']:.2f} | PCA-15 Sil={row['pca15_cos_sil_mean']:.3f} | ARI={row['subsample_ari_mean']:.2f}",
            fontsize=9.6,
        )
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    fig.suptitle("Figure 5. Null-Model Trap: UMAP-2D Hallucinates Tight Clusters (High Silhouette) on Pure Noise", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage1_null_model_trap.png", close=close)
    return fig


def render_stage1_figures(
    df: pd.DataFrame,
    cos_df: pd.DataFrame,
    pca2_raw: np.ndarray,
    umap2_raw: np.ndarray,
    umap2_centered: np.ndarray,
    pca_evr_cum: np.ndarray,
    k_df: pd.DataFrame,
    methods_df: pd.DataFrame,
    boot_records: pd.DataFrame,
    null_df: pd.DataFrame,
    null_viz: dict[str, Any],
    close: bool = True,
) -> None:
    """Render and save all 5 Stage 1 figures."""
    plot_eda_cosine(df, cos_df, close=close)
    plot_pca_vs_umap(df, pca2_raw, umap2_raw, umap2_centered, pca_evr_cum, close=close)
    plot_k_selection(k_df, close=close)
    plot_stability_and_centering(methods_df, boot_records, close=close)
    plot_null_trap(null_df, null_viz, close=close)


def run_stage1() -> dict[str, Any]:
    """Execute full Stage 1 pipeline and save CSV, JSON, and PNG artifacts."""
    t0 = time.perf_counter()
    ensure_dirs()
    set_seed(SEED)

    df, X_raw = load_data_and_embeddings()
    X_centered = language_center_embeddings(df, X_raw)

    cos_df = compute_cosine_structure(df, X_raw, X_centered)
    cos_df.to_csv(RES_DIR / "stage1_cosine_structure.csv", index=False)

    # PCA 15D & 2D + variance curve
    pca_full = PCA(n_components=50, random_state=SEED).fit(X_raw)
    pca_evr_cum = np.cumsum(pca_full.explained_variance_ratio_)
    pca15_raw = normalize(PCA(n_components=15, random_state=SEED).fit_transform(X_raw), norm="l2")
    pca15_cnt = normalize(PCA(n_components=15, random_state=SEED).fit_transform(X_centered), norm="l2")
    pca2_raw = PCA(n_components=2, random_state=SEED).fit_transform(X_raw)

    umap15_raw_by_seed = {s: _umap_transform(X_raw, n_components=15, seed=s) for s in SEEDS_5}
    umap15_cnt_by_seed = {s: _umap_transform(X_centered, n_components=15, seed=s) for s in SEEDS_5}
    umap15_raw = umap15_raw_by_seed[SEED]
    umap15_cnt = umap15_cnt_by_seed[SEED]
    umap2_raw = _umap_transform(X_raw, n_components=2, seed=SEED)
    umap2_cnt = _umap_transform(X_centered, n_components=2, seed=SEED)

    k_df = evaluate_k_sweep(df, pca15_raw, X_raw, umap15_raw_by_seed=umap15_raw_by_seed)
    k_df.to_csv(RES_DIR / "stage1_k_sweep.csv", index=False)

    methods_df, dbscan_df = compare_methods_and_centering(
        df,
        X_raw,
        X_centered,
        pca15_raw,
        pca15_cnt,
        umap_raw_by_seed=umap15_raw_by_seed,
        umap_cnt_by_seed=umap15_cnt_by_seed,
    )
    methods_df.to_csv(RES_DIR / "stage1_methods_comparison.csv", index=False)
    dbscan_df.to_csv(RES_DIR / "stage1_dbscan_sweep.csv", index=False)

    boot_summary, boot_records = evaluate_bootstrap_stability(X_raw, pca15_raw, umap15_raw, k=7)
    boot_summary.to_csv(RES_DIR / "stage1_bootstrap_stability.csv", index=False)
    boot_records.to_csv(RES_DIR / "stage1_bootstrap_raw.csv", index=False)

    # Cluster profiles on Raw UMAP-15 (shows language capture) & Centered UMAP-15 (shows topic capture)
    lbl_raw_k7 = KMeans(n_clusters=7, n_init=10, random_state=SEED).fit_predict(umap15_raw)
    lbl_cnt_k7 = KMeans(n_clusters=7, n_init=10, random_state=SEED).fit_predict(umap15_cnt)
    prof_raw = build_cluster_profiles(df, umap15_raw, lbl_raw_k7, "Raw Embeddings (k=7)")
    prof_cnt = build_cluster_profiles(df, umap15_cnt, lbl_cnt_k7, "Language-Centered Embeddings (k=7)")
    profiles_df = pd.concat([prof_raw, prof_cnt], ignore_index=True)
    profiles_df.to_csv(RES_DIR / "stage1_cluster_profiles.csv", index=False)

    null_df, null_viz = run_null_model_trap(X_raw, pca15_raw, k=7, umap2_real=umap2_raw)
    null_df.to_csv(RES_DIR / "stage1_null_trap.csv", index=False)

    render_stage1_figures(
        df=df,
        cos_df=cos_df,
        pca2_raw=pca2_raw,
        umap2_raw=umap2_raw,
        umap2_centered=umap2_cnt,
        pca_evr_cum=pca_evr_cum,
        k_df=k_df,
        methods_df=methods_df,
        boot_records=boot_records,
        null_df=null_df,
        null_viz=null_viz,
    )

    metrics_payload = {
        "thesis": "In multilingual text, clusters capture language before meaning.",
        "pca_explained_variance": {
            "2d": round(float(pca_evr_cum[1]), 4),
            "15d": round(float(pca_evr_cum[14]), 4),
            "50d": round(float(pca_evr_cum[49]), 4),
        },
        "cosine_structure": cos_df.to_dict(orient="records"),
        "methods_comparison": methods_df.to_dict(orient="records"),
        "dbscan_sweep": dbscan_df.to_dict(orient="records"),
        "bootstrap_stability": boot_summary.to_dict(orient="records"),
        "null_trap": null_df.to_dict(orient="records"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    STAGE1_METRICS_JSON.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Stage 1 completed cleanly in {metrics_payload['elapsed_seconds']}s.")
    return metrics_payload


if __name__ == "__main__":
    run_stage1()
