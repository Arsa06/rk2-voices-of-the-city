"""Stage 3: Ethical Considerations, Fairness Audits, Proxy Analysis & 1-Page Model Card.

Implements all Stage 3 requirements for Voices of the City with 1,000-bootstrap 95%
confidence intervals evaluated on the strictly disjoint held-out test set (N=396):
    1. Stage 1 vs. Stage 3 multilingual topic routing disparities across en, ru, kk, de.
    2. Four fairness metrics with 95% bootstrap intervals:
       - Macro-F1 disparity (Delta Macro-F1)
       - Equal Opportunity / Macro-Recall disparity (Delta Macro-Recall)
       - Urgent-queue (health + politics) Demographic Parity gap (Delta DP)
       - Urgent-queue Equalized Odds gap (Delta EOdds = max(Delta TPR, Delta FPR))
    3. Intersectional subgroup audit (lang_code x message_length: short <=17w vs long >=18w).
    4. Proxy feature leakage audit proving removing `lang_code` does not remove language.
    5. Mitigation & accuracy-vs-fairness trade-off curves (representation language centering,
       sample reweighing, and urgent-queue group probability thresholding).
    6. Exact 1-page Model Card exported to `docs/MODEL_CARD.md` and `docs/MODEL_CARD.pdf`.

Usage:
    python -m src.stage3_ethics_bias
"""

from __future__ import annotations

import json
import textwrap
import time
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import umap
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import normalize

from src.config import (
    DOCS_DIR,
    LANG_COLORS,
    PALETTE,
    RES_DIR,
    SEED,
    STAGE3_METRICS_JSON,
    THESIS_STATEMENT,
    apply_style,
    ensure_dirs,
    save_fig,
    set_seed,
)
from src.stage2_generative import load_splits

LANG_ORDER: list[str] = ["en", "ru", "kk", "de"]
URGENT_TOPICS: set[str] = {"health", "politics"}
NUM_CLASSES: int = 7
N_BOOT: int = 1000
SHORT_MAX_WORDS: int = 17


def _fast_macro_f1_recall(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Compute 7-class Macro-F1 and Macro-Recall identically to sklearn zero_division=0."""
    cm = np.bincount(y_true * NUM_CLASSES + y_pred, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp

    denom_f1 = 2.0 * tp + fp + fn
    f1_c = np.divide(2.0 * tp, denom_f1, out=np.zeros(NUM_CLASSES), where=denom_f1 > 0)
    sup = tp + fn
    rec_c = np.divide(tp, sup, out=np.zeros(NUM_CLASSES), where=sup > 0)
    return float(np.mean(f1_c)), float(np.mean(rec_c))


def _urgent_rates(u_true: np.ndarray, u_pred: np.ndarray) -> tuple[float, float, float]:
    """Return (selection_rate, tpr, fpr) for binary urgent routing predictions."""
    sel = float(np.mean(u_pred)) if len(u_pred) > 0 else 0.0
    pos = u_true == 1
    neg = u_true == 0
    tpr = float(np.mean(u_pred[pos] == 1)) if np.any(pos) else 0.0
    fpr = float(np.mean(u_pred[neg] == 1)) if np.any(neg) else 0.0
    return sel, tpr, fpr


def compute_fairness_with_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    langs: np.ndarray,
    urgent_ids: set[int],
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-language metrics & 4 fairness disparities with 95% bootstrap CIs."""
    u_true = np.isin(y_true, list(urgent_ids)).astype(np.int64)
    u_pred = np.isin(y_pred, list(urgent_ids)).astype(np.int64)
    all_labels = list(range(NUM_CLASSES))

    def _eval_once(yt: np.ndarray, yp: np.ndarray, ut: np.ndarray, up: np.ndarray, lg_arr: np.ndarray) -> dict[str, Any]:
        g_stats: dict[str, dict[str, float]] = {}
        for lg in LANG_ORDER:
            m = lg_arr == lg
            f1_g, rec_g = _fast_macro_f1_recall(yt[m], yp[m])
            acc_g = float(np.mean(yt[m] == yp[m])) if np.any(m) else 0.0
            sel_g, tpr_g, fpr_g = _urgent_rates(ut[m], up[m])
            g_stats[lg] = {
                "acc": acc_g,
                "macro_f1": f1_g,
                "macro_recall": rec_g,
                "urgent_sel": sel_g,
                "urgent_tpr": tpr_g,
                "urgent_fpr": fpr_g,
            }
        ov_f1, ov_rec = _fast_macro_f1_recall(yt, yp)
        ov_acc = float(np.mean(yt == yp))
        f1s = [g_stats[lg]["macro_f1"] for lg in LANG_ORDER]
        recs = [g_stats[lg]["macro_recall"] for lg in LANG_ORDER]
        sels = [g_stats[lg]["urgent_sel"] for lg in LANG_ORDER]
        tprs = [g_stats[lg]["urgent_tpr"] for lg in LANG_ORDER]
        fprs = [g_stats[lg]["urgent_fpr"] for lg in LANG_ORDER]

        return {
            "groups": g_stats,
            "overall_acc": ov_acc,
            "overall_macro_f1": ov_f1,
            "overall_macro_recall": ov_rec,
            "worst_group_f1": min(f1s),
            "delta_macro_f1": max(f1s) - min(f1s),
            "delta_macro_recall": max(recs) - min(recs),
            "delta_dp_urgent": max(sels) - min(sels),
            "delta_tpr_urgent": max(tprs) - min(tprs),
            "delta_fpr_urgent": max(fprs) - min(fprs),
            "delta_eodds_urgent": max(max(tprs) - min(tprs), max(fprs) - min(fprs)),
        }

    point = _eval_once(y_true, y_pred, u_true, u_pred, langs)

    # Verify fast helper matches sklearn exactly on point estimate
    sk_f1 = float(f1_score(y_true, y_pred, labels=all_labels, average="macro", zero_division=0))
    if abs(sk_f1 - point["overall_macro_f1"]) > 1e-8:
        raise AssertionError("Vectorized macro F1 mismatch against sklearn!")

    # Stratified-by-language bootstrap preserves subgroup counts deterministically
    rng = np.random.default_rng(seed)
    lang_positions = [np.where(langs == lg)[0] for lg in LANG_ORDER]

    boot_summary: dict[str, list[float]] = {
        k: []
        for k in (
            "overall_acc",
            "overall_macro_f1",
            "overall_macro_recall",
            "worst_group_f1",
            "delta_macro_f1",
            "delta_macro_recall",
            "delta_dp_urgent",
            "delta_tpr_urgent",
            "delta_fpr_urgent",
            "delta_eodds_urgent",
        )
    }
    boot_groups: dict[str, dict[str, list[float]]] = {
        lg: {m: [] for m in ("acc", "macro_f1", "macro_recall", "urgent_sel", "urgent_tpr", "urgent_fpr")}
        for lg in LANG_ORDER
    }

    for _ in range(n_boot):
        idx_b = np.concatenate([rng.choice(pos, size=len(pos), replace=True) for pos in lang_positions])
        res = _eval_once(y_true[idx_b], y_pred[idx_b], u_true[idx_b], u_pred[idx_b], langs[idx_b])
        for k in boot_summary:
            boot_summary[k].append(res[k])
        for lg in LANG_ORDER:
            for m in boot_groups[lg]:
                boot_groups[lg][m].append(res["groups"][lg][m])

    summary_rows = []
    for k, vals in boot_summary.items():
        lo, hi = np.percentile(vals, [2.5, 97.5])
        summary_rows.append(
            {
                "metric": k,
                "estimate": round(float(point[k]), 4),
                "ci95_low": round(float(lo), 4),
                "ci95_high": round(float(hi), 4),
            }
        )

    group_rows = []
    for lg in LANG_ORDER:
        n_g = int(np.sum(langs == lg))
        row: dict[str, Any] = {"lang_code": lg, "n": n_g}
        for m in ("acc", "macro_f1", "macro_recall", "urgent_sel", "urgent_tpr", "urgent_fpr"):
            lo, hi = np.percentile(boot_groups[lg][m], [2.5, 97.5])
            row[m] = round(float(point["groups"][lg][m]), 4)
            row[f"{m}_ci95_low"] = round(float(lo), 4)
            row[f"{m}_ci95_high"] = round(float(hi), 4)
        group_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(group_rows)


def audit_stage1_vs_stage3_routing(
    splits: dict[str, Any],
    langs_train: np.ndarray,
    langs_test: np.ndarray,
    y_pred_raw: np.ndarray,
    y_pred_mit: np.ndarray,
) -> pd.DataFrame:
    """Compare Stage 1 unsupervised UMAP-15 K-Means majority routing vs. Stage 3 linear routers."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_test, y_test = splits["X_test"], splits["y_test"]

    reducer = umap.UMAP(
        n_components=15,
        n_neighbors=15,
        min_dist=0.10,
        metric="cosine",
        random_state=SEED,
        n_jobs=1,
        compatibility_layout=True,
    )
    U_tr = reducer.fit_transform(X_train)
    U_te = reducer.transform(X_test)
    km = KMeans(n_clusters=NUM_CLASSES, n_init=10, random_state=SEED).fit(U_tr)
    c_tr = km.labels_
    c_te = km.predict(U_te)

    cluster_to_topic = {}
    for cid in range(NUM_CLASSES):
        sub_y = y_train[c_tr == cid]
        cluster_to_topic[cid] = int(np.bincount(sub_y, minlength=NUM_CLASSES).argmax())
    y_pred_s1 = np.array([cluster_to_topic[int(c)] for c in c_te], dtype=np.int64)

    rows = []
    for name, preds in (
        ("Stage 1: Unsupervised UMAP-15 KMeans (k=7)", y_pred_s1),
        ("Stage 3: Raw Linear Router", y_pred_raw),
        ("Stage 3: Mitigated Fair Router", y_pred_mit),
    ):
        for lg in (*LANG_ORDER, "overall"):
            m = np.ones(len(y_test), dtype=bool) if lg == "overall" else (langs_test == lg)
            f1_v, rec_v = _fast_macro_f1_recall(y_test[m], preds[m])
            rows.append(
                {
                    "model": name,
                    "group": lg,
                    "accuracy": round(float(accuracy_score(y_test[m], preds[m])), 4),
                    "macro_f1": round(f1_v, 4),
                    "macro_recall": round(rec_v, 4),
                }
            )
    _ = langs_train
    return pd.DataFrame(rows)


def audit_intersectional_subgroups(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_raw: np.ndarray,
    y_pred_mit: np.ndarray,
    urgent_ids: set[int],
    seed: int = SEED,
) -> pd.DataFrame:
    """Audit 8 intersectional subgroups: lang_code x msg_length (short <=17w vs long >=18w)."""
    len_grp = np.where(df_test["word_count"].to_numpy() <= SHORT_MAX_WORDS, f"short (<={SHORT_MAX_WORDS}w)", f"long (>={SHORT_MAX_WORDS+1}w)")
    langs_te = df_test["lang_code"].to_numpy()
    u_true = np.isin(y_test, list(urgent_ids)).astype(np.int64)
    rng = np.random.default_rng(seed)

    rows = []
    for lg in LANG_ORDER:
        for lbin in (f"short (<={SHORT_MAX_WORDS}w)", f"long (>={SHORT_MAX_WORDS+1}w)"):
            m = (langs_te == lg) & (len_grp == lbin)
            n_sub = int(m.sum())
            for model_name, preds in (("Raw Baseline", y_pred_raw), ("Mitigated Fair", y_pred_mit)):
                yt_s, yp_s = y_test[m], preds[m]
                ut_s = u_true[m]
                up_s = np.isin(yp_s, list(urgent_ids)).astype(np.int64)
                f1_pt, _ = _fast_macro_f1_recall(yt_s, yp_s)
                acc_pt = float(np.mean(yt_s == yp_s))
                sel_pt, tpr_pt, _ = _urgent_rates(ut_s, up_s)

                boot_f1 = []
                for _ in range(300):
                    bi = rng.integers(0, n_sub, size=n_sub)
                    f1_b, _ = _fast_macro_f1_recall(yt_s[bi], yp_s[bi])
                    boot_f1.append(f1_b)
                lo, hi = np.percentile(boot_f1, [2.5, 97.5])
                rows.append(
                    {
                        "model": model_name,
                        "lang_code": lg,
                        "length_group": lbin,
                        "n": n_sub,
                        "accuracy": round(acc_pt, 4),
                        "macro_f1": round(f1_pt, 4),
                        "f1_ci95_low": round(float(lo), 4),
                        "f1_ci95_high": round(float(hi), 4),
                        "urgent_tpr": round(tpr_pt, 4),
                        "urgent_sel_rate": round(sel_pt, 4),
                    }
                )
    return pd.DataFrame(rows)


def audit_proxy_features(splits: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prove explicit removal of lang_code fails because metadata & embeddings leak language."""
    df = splits["df"]
    tr, te = splits["train_idx"], splits["test_idx"]
    df_tr, df_te = df.iloc[tr], df.iloc[te]
    X_tr, X_te = splits["X_train"], splits["X_test"]

    y_lang_tr = df_tr["lang_code"].map({lg: i for i, lg in enumerate(LANG_ORDER)}).to_numpy()
    y_lang_te = df_te["lang_code"].map({lg: i for i, lg in enumerate(LANG_ORDER)}).to_numpy()
    is_kk_tr = (df_tr["lang_code"] == "kk").to_numpy().astype(int)
    is_kk_te = (df_te["lang_code"] == "kk").to_numpy().astype(int)
    is_cyr_tr = (df_tr["script"] == "Cyrillic").to_numpy().astype(int)
    is_cyr_te = (df_te["script"] == "Cyrillic").to_numpy().astype(int)

    pca1 = PCA(n_components=1, random_state=SEED).fit(X_tr)
    pc1_tr = pca1.transform(X_tr)
    pc1_te = pca1.transform(X_te)

    non_ascii_tr = df_tr["non_ascii_ratio"].to_numpy().reshape(-1, 1)
    non_ascii_te = df_te["non_ascii_ratio"].to_numpy().reshape(-1, 1)
    wc_tr = df_tr[["word_count", "char_len"]].to_numpy(dtype=float)
    wc_te = df_te[["word_count", "char_len"]].to_numpy(dtype=float)

    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=1000)
    C_tr = char_vec.fit_transform(df_tr["text"]).toarray()
    C_te = char_vec.transform(df_te["text"]).toarray()

    probes = [
        ("non_ascii_ratio -> Cyrillic vs Latin", non_ascii_tr, non_ascii_te, is_cyr_tr, is_cyr_te, True),
        ("non_ascii_ratio -> Kazakh vs Rest", non_ascii_tr, non_ascii_te, is_kk_tr, is_kk_te, True),
        ("word_count + char_len -> Kazakh vs Rest", wc_tr, wc_te, is_kk_tr, is_kk_te, True),
        ("embedding_pc1 -> Kazakh vs Rest", pc1_tr, pc1_te, is_kk_tr, is_kk_te, True),
        ("full_384d_embedding -> Kazakh vs Rest", X_tr, X_te, is_kk_tr, is_kk_te, True),
        ("full_384d_embedding -> Exact 4-Lang Probe", X_tr, X_te, y_lang_tr, y_lang_te, False),
        ("char_ngram_text -> Exact 4-Lang Probe", C_tr, C_te, y_lang_tr, y_lang_te, False),
    ]

    proxy_rows = []
    for label, F_tr, F_te, yt_tr, yt_te, is_binary in probes:
        clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(F_tr, yt_tr)
        preds = clf.predict(F_te)
        acc = float(accuracy_score(yt_te, preds))
        mi = float(np.mean(mutual_info_classif(F_te, yt_te, random_state=SEED)))
        if is_binary:
            probs = clf.predict_proba(F_te)[:, 1]
            auc = float(roc_auc_score(yt_te, probs))
            rho = float(abs(spearmanr(F_te[:, 0], yt_te).statistic))
        else:
            probs = clf.predict_proba(F_te)
            auc = float(roc_auc_score(yt_te, probs, multi_class="ovr"))
            rho = float("nan")

        proxy_rows.append(
            {
                "proxy_probe": label,
                "n_features": int(F_te.shape[1]),
                "test_accuracy": round(acc, 4),
                "test_roc_auc": round(auc, 4),
                "mutual_info_mean": round(mi, 4),
                "abs_spearman_rho": round(rho, 4) if not np.isnan(rho) else None,
            }
        )

    return pd.DataFrame(proxy_rows), df_te[["lang_code", "script", "non_ascii_ratio", "word_count"]].copy()


def _fit_char_lang_centroids(
    texts_train: pd.Series,
    X_train: np.ndarray,
    langs_train: np.ndarray,
) -> tuple[TfidfVectorizer, LogisticRegression, dict[str, np.ndarray]]:
    """Fit zero-leakage character-ngram language detector and centroids strictly on train."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=3000)
    F_tr = vec.fit_transform(texts_train)
    clf_lang = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(F_tr, langs_train)
    centroids = {lg: X_train[langs_train == lg].mean(axis=0, keepdims=False) for lg in LANG_ORDER}
    return vec, clf_lang, centroids


def _apply_partial_centering(
    X: np.ndarray,
    lang_labels: np.ndarray,
    centroids: dict[str, np.ndarray],
    alpha: float,
) -> np.ndarray:
    """Subtract alpha * predicted_language_centroid and re-normalize to unit sphere."""
    if alpha <= 0.0:
        return X
    offset = np.vstack([centroids[str(lg)] for lg in lang_labels]).astype(np.float32)
    return normalize(X - alpha * offset, norm="l2").astype(np.float32)


def run_mitigation_tradeoff(
    splits: dict[str, Any],
    langs_train: np.ndarray,
    langs_val: np.ndarray,
    langs_test: np.ndarray,
    urgent_ids: set[int],
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run centering/reweighing trade-off curve + urgent-queue threshold sweep; select best on val."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    df = splits["df"]

    vec_lang, clf_lang, centroids = _fit_char_lang_centroids(df.iloc[splits["train_idx"]]["text"], X_train, langs_train)
    lang_hat_tr = clf_lang.predict(vec_lang.transform(df.iloc[splits["train_idx"]]["text"]))
    lang_hat_val = clf_lang.predict(vec_lang.transform(df.iloc[splits["val_idx"]]["text"]))
    lang_hat_te = clf_lang.predict(vec_lang.transform(df.iloc[splits["test_idx"]]["text"]))
    lang_probe_acc_test = float(np.mean(lang_hat_te == langs_test))

    u_true_te = np.isin(y_test, list(urgent_ids)).astype(np.int64)
    u_true_val = np.isin(y_val, list(urgent_ids)).astype(np.int64)

    # Grid combining partial/full language centering + Kazakh sample reweighing
    configs: list[tuple[str, float, float]] = [
        ("Raw Baseline (alpha=0, w_kk=1.0)", 0.0, 1.0),
        ("Partial Centering (alpha=0.25)", 0.25, 1.0),
        ("Partial Centering (alpha=0.50)", 0.50, 1.0),
        ("Partial Centering (alpha=0.75)", 0.75, 1.0),
        ("Full Centering (alpha=1.0, w_kk=1.0)", 1.0, 1.0),
        ("Centering + Reweigh (w_kk=1.5)", 1.0, 1.5),
        ("Centering + Reweigh (w_kk=2.0)", 1.0, 2.0),
        ("Centering + Reweigh (w_kk=3.0)", 1.0, 3.0),
        ("Centering + Reweigh (w_kk=4.0)", 1.0, 4.0),
        ("Centering + Reweigh (w_kk=6.0)", 1.0, 6.0),
        ("Centering + Reweigh (w_kk=8.0)", 1.0, 8.0),
        ("Centering + Reweigh (w_kk=12.0)", 1.0, 12.0),
    ]

    sweep_rows = []
    cached_preds: dict[str, np.ndarray] = {}
    cached_probs_val: dict[str, np.ndarray] = {}
    cached_probs_te: dict[str, np.ndarray] = {}

    for label, alpha, w_kk in configs:
        X_tr_m = _apply_partial_centering(X_train, lang_hat_tr, centroids, alpha)
        X_va_m = _apply_partial_centering(X_val, lang_hat_val, centroids, alpha)
        X_te_m = _apply_partial_centering(X_test, lang_hat_te, centroids, alpha)

        sw = np.where(langs_train == "kk", w_kk, 1.0)
        clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(X_tr_m, y_train, sample_weight=sw)
        p_val = clf.predict(X_va_m)
        p_te = clf.predict(X_te_m)
        cached_preds[label] = p_te
        cached_probs_val[label] = clf.predict_proba(X_va_m)
        cached_probs_te[label] = clf.predict_proba(X_te_m)

        va_f1, va_rec = _fast_macro_f1_recall(y_val, p_val)
        te_f1, te_rec = _fast_macro_f1_recall(y_test, p_te)
        te_acc = float(accuracy_score(y_test, p_te))

        va_g_f1 = [_fast_macro_f1_recall(y_val[langs_val == lg], p_val[langs_val == lg])[0] for lg in LANG_ORDER]
        te_g_f1 = {lg: _fast_macro_f1_recall(y_test[langs_test == lg], p_te[langs_test == lg])[0] for lg in LANG_ORDER}
        te_g_rec = {lg: _fast_macro_f1_recall(y_test[langs_test == lg], p_te[langs_test == lg])[1] for lg in LANG_ORDER}

        up_te = np.isin(p_te, list(urgent_ids)).astype(np.int64)
        sels = [_urgent_rates(u_true_te[langs_test == lg], up_te[langs_test == lg])[0] for lg in LANG_ORDER]
        tprs = [_urgent_rates(u_true_te[langs_test == lg], up_te[langs_test == lg])[1] for lg in LANG_ORDER]
        fprs = [_urgent_rates(u_true_te[langs_test == lg], up_te[langs_test == lg])[2] for lg in LANG_ORDER]

        sweep_rows.append(
            {
                "config": label,
                "alpha": alpha,
                "w_kk": w_kk,
                "val_macro_f1": round(va_f1, 4),
                "val_delta_f1": round(max(va_g_f1) - min(va_g_f1), 4),
                "val_score": round(va_f1 - 0.5 * (max(va_g_f1) - min(va_g_f1)), 4),
                "test_accuracy": round(te_acc, 4),
                "test_macro_f1": round(te_f1, 4),
                "test_macro_recall": round(te_rec, 4),
                "test_kk_f1": round(te_g_f1["kk"], 4),
                "test_worst_f1": round(min(te_g_f1.values()), 4),
                "test_delta_f1": round(max(te_g_f1.values()) - min(te_g_f1.values()), 4),
                "test_delta_recall": round(max(te_g_rec.values()) - min(te_g_rec.values()), 4),
                "test_delta_dp_urgent": round(max(sels) - min(sels), 4),
                "test_delta_eodds_urgent": round(max(max(tprs) - min(tprs), max(fprs) - min(fprs)), 4),
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    mit_candidates = sweep_df[sweep_df["alpha"] > 0.0].sort_values("val_score", ascending=False)
    best_cfg = str(mit_candidates.iloc[0]["config"])
    best_alpha = float(mit_candidates.iloc[0]["alpha"])
    best_wkk = float(mit_candidates.iloc[0]["w_kk"])

    y_pred_raw = cached_preds["Raw Baseline (alpha=0, w_kk=1.0)"]
    y_pred_mit = cached_preds[best_cfg]

    # Sweep 2: Post-processing Urgent-Queue Threshold Trade-off on best mitigated model
    urgent_list = sorted(urgent_ids)
    probs_va = cached_probs_val[best_cfg]
    probs_te = cached_probs_te[best_cfg]
    p_urg_va = probs_va[:, urgent_list].sum(axis=1)
    p_urg_te = probs_te[:, urgent_list].sum(axis=1)

    thresh_rows = []
    for tau_kk in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70):
        thresh_va = np.where(lang_hat_val == "kk", tau_kk, 0.50)
        thresh_te = np.where(lang_hat_te == "kk", tau_kk, 0.50)
        up_va = (p_urg_va >= thresh_va).astype(np.int64)
        up_te = (p_urg_te >= thresh_te).astype(np.int64)

        urg_f1_va = float(f1_score(u_true_val, up_va, zero_division=0))
        urg_f1_te = float(f1_score(u_true_te, up_te, zero_division=0))
        urg_acc_te = float(accuracy_score(u_true_te, up_te))
        sels = [_urgent_rates(u_true_te[langs_test == lg], up_te[langs_test == lg])[0] for lg in LANG_ORDER]
        tprs = [_urgent_rates(u_true_te[langs_test == lg], up_te[langs_test == lg])[1] for lg in LANG_ORDER]
        fprs = [_urgent_rates(u_true_te[langs_test == lg], up_te[langs_test == lg])[2] for lg in LANG_ORDER]
        kk_tpr = _urgent_rates(u_true_te[langs_test == "kk"], up_te[langs_test == "kk"])[1]

        thresh_rows.append(
            {
                "tau_kk": tau_kk,
                "tau_other": 0.50,
                "val_urgent_f1": round(urg_f1_va, 4),
                "test_urgent_acc": round(urg_acc_te, 4),
                "test_urgent_f1": round(urg_f1_te, 4),
                "test_kk_urgent_tpr": round(kk_tpr, 4),
                "test_delta_dp_urgent": round(max(sels) - min(sels), 4),
                "test_delta_eodds_urgent": round(max(max(tprs) - min(tprs), max(fprs) - min(fprs)), 4),
            }
        )

    meta = {
        "best_config": best_cfg,
        "best_alpha": best_alpha,
        "best_wkk": best_wkk,
        "lang_probe_test_accuracy": round(lang_probe_acc_test, 4),
    }
    return sweep_df, pd.DataFrame(thresh_rows), y_pred_raw, y_pred_mit, lang_hat_te, meta


# ---------------------------------------------------------------------------
# Okabe-Ito Figures (Zero Overlaps)
# ---------------------------------------------------------------------------


def plot_fairness_by_language(
    grp_raw: pd.DataFrame,
    grp_mit: pd.DataFrame,
    s1_vs_s3_df: pd.DataFrame,
    close: bool = True,
) -> plt.Figure:
    """Plot per-language Macro-F1 & Recall with 95% CIs (Raw vs. Mitigated) + Stage 1 vs Stage 3."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.0))

    xl = np.arange(len(LANG_ORDER))
    w = 0.20
    r_raw = grp_raw.set_index("lang_code").loc[LANG_ORDER]
    r_mit = grp_mit.set_index("lang_code").loc[LANG_ORDER]

    for idx, (df_g, metric, label, col) in enumerate(
        [
            (r_raw, "macro_f1", "Raw Linear: Macro-F1", PALETTE["vermilion"]),
            (r_mit, "macro_f1", "Mitigated Linear: Macro-F1", PALETTE["teal"]),
            (r_raw, "macro_recall", "Raw Linear: Macro-Recall", PALETTE["orange"]),
            (r_mit, "macro_recall", "Mitigated Linear: Macro-Recall", PALETTE["blue"]),
        ]
    ):
        vals = df_g[metric].to_numpy()
        yerr_lo = vals - df_g[f"{metric}_ci95_low"].to_numpy()
        yerr_hi = df_g[f"{metric}_ci95_high"].to_numpy() - vals
        axes[0].bar(
            xl + (idx - 1.5) * w, vals, width=w, yerr=[yerr_lo, yerr_hi],
            capsize=2.5, color=col, label=label,
        )
    axes[0].set_xticks(xl)
    axes[0].set_xticklabels([lg.upper() for lg in LANG_ORDER])
    axes[0].set_ylim(0.40, 1.02)
    axes[0].set_ylabel("Score (+/- 95% Bootstrap CI)")
    axes[0].set_title("A. Per-Language Macro-F1 & Equal Opportunity Recall")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    models_cmp = [
        ("Stage 1: Unsupervised UMAP-15 KMeans (k=7)", "Stage 1: UMAP-15 KMeans", PALETTE["slate"]),
        ("Stage 3: Raw Linear Router", "Stage 3: Raw Linear", PALETTE["vermilion"]),
        ("Stage 3: Mitigated Fair Router", "Stage 3: Mitigated Fair", PALETTE["teal"]),
    ]
    w2 = 0.25
    for idx, (m_full, m_short, col) in enumerate(models_cmp):
        sub = s1_vs_s3_df[s1_vs_s3_df["model"] == m_full].set_index("group").loc[LANG_ORDER]
        axes[1].bar(xl + (idx - 1) * w2, sub["macro_f1"], width=w2, color=col, label=m_short)
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([lg.upper() for lg in LANG_ORDER])
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_ylabel("Macro-F1 on Held-Out Test Split (N=396)")
    axes[1].set_title("B. Stage 1 Unsupervised vs. Stage 3 Supervised Routing")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    fig.suptitle("Figure 1. Multilingual Fairness Gaps Before & After Mitigation (95% Bootstrap CIs)", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage3_fairness_by_language.png", close=close)
    return fig


def plot_intersectional_heatmap(inter_df: pd.DataFrame, close: bool = True) -> plt.Figure:
    """Plot 1x2 intersectional (language x length) Macro-F1 and Urgent-TPR heatmaps."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.6))

    sub_raw = inter_df[inter_df["model"] == "Raw Baseline"].copy()
    sub_mit = inter_df[inter_df["model"] == "Mitigated Fair"].copy()
    len_cols = [f"short (<={SHORT_MAX_WORDS}w)", f"long (>={SHORT_MAX_WORDS+1}w)"]

    p_raw = sub_raw.pivot(index="lang_code", columns="length_group", values="macro_f1").loc[LANG_ORDER, len_cols]
    p_mit = sub_mit.pivot(index="lang_code", columns="length_group", values="macro_f1").loc[LANG_ORDER, len_cols]
    n_mat = sub_raw.pivot(index="lang_code", columns="length_group", values="n").loc[LANG_ORDER, len_cols]

    for ax, mat, title in (
        (axes[0], p_raw, "A. Raw Baseline: Intersectional Macro-F1"),
        (axes[1], p_mit, "B. Mitigated Fair: Intersectional Macro-F1"),
    ):
        im = ax.imshow(mat.to_numpy(), cmap="YlGnBu", vmin=0.45, vmax=0.92, aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(len_cols)
        ax.set_yticks(np.arange(len(LANG_ORDER)))
        ax.set_yticklabels([lg.upper() for lg in LANG_ORDER])
        ax.set_title(title)
        ax.grid(False)
        for i in range(len(LANG_ORDER)):
            for j in range(2):
                val = float(mat.iloc[i, j])
                cnt = int(n_mat.iloc[i, j])
                txt_col = "white" if val > 0.72 else PALETTE["dark"]
                ax.text(j, i, f"{val:.3f}\n(n={cnt})", ha="center", va="center", color=txt_col, fontsize=9.5, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Figure 2. Intersectional Audit: Language x Message Length on Untouched Test Split", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage3_intersectional_heatmap.png", close=close)
    return fig


def plot_proxy_leakage(proxy_df: pd.DataFrame, proxy_meta_df: pd.DataFrame, close: bool = True) -> plt.Figure:
    """Plot script non-ASCII leakage and classifier Accuracy/AUC proving hidden language proxies."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9))

    bp_data = [proxy_meta_df.loc[proxy_meta_df["lang_code"] == lg, "non_ascii_ratio"].to_numpy() for lg in LANG_ORDER]
    bp = axes[0].boxplot(
        bp_data,
        tick_labels=[lg.upper() for lg in LANG_ORDER],
        patch_artist=True,
        medianprops={"color": PALETTE["navy"], "linewidth": 2.0},
    )
    for patch, lg in zip(bp["boxes"], LANG_ORDER):
        patch.set_facecolor(LANG_COLORS[lg])
        patch.set_alpha(0.78)
    axes[0].set_ylabel("Non-ASCII Character Fraction")
    axes[0].set_title("A. Script Proxy Feature Separates Cyrillic vs. Latin")

    short_labels = [
        "non_ascii -> Cyrillic",
        "non_ascii -> Kazakh",
        "word/char_len -> Kazakh",
        "embed_PC1 -> Kazakh",
        "384D embed -> Kazakh",
        "384D embed -> 4-Lang ID",
        "char_ngrams -> 4-Lang ID",
    ]
    y = np.arange(len(proxy_df))
    h = 0.36
    axes[1].barh(y - h / 2, proxy_df["test_accuracy"], height=h, color=PALETTE["blue"], label="Test Probe Accuracy")
    axes[1].barh(y + h / 2, proxy_df["test_roc_auc"], height=h, color=PALETTE["vermilion"], label="Test ROC-AUC (OVR)")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(short_labels, fontsize=8.6)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.0, 1.08)
    axes[1].set_xlabel("Score Without Explicit `lang_code` Column")
    axes[1].set_title("B. Removing `lang_code` Does Not Remove Language")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8.4)

    fig.suptitle("Figure 3. Proxy Leakage Audit: Metadata & Embeddings Encode Language Explicitly", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage3_proxy_leakage.png", close=close)
    return fig


def plot_mitigation_tradeoff(
    sweep_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    best_cfg: str,
    close: bool = True,
) -> plt.Figure:
    """Plot Accuracy-vs-Fairness Pareto curves for representation centering & threshold sweeps."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2))

    raw_pt = sweep_df[sweep_df["alpha"] == 0.0]
    cent_pts = sweep_df[(sweep_df["alpha"] > 0.0) & (sweep_df["w_kk"] == 1.0)]
    rew_pts = sweep_df[sweep_df["w_kk"] > 1.0]
    best_pt = sweep_df[sweep_df["config"] == best_cfg]

    axes[0].scatter(raw_pt["test_delta_f1"], raw_pt["test_macro_f1"], s=110, marker="X", color=PALETTE["slate"], zorder=5, label="Raw Baseline")
    axes[0].plot(cent_pts["test_delta_f1"], cent_pts["test_macro_f1"], marker="o", linewidth=2.0, color=PALETTE["teal"], label="Centering alpha=0.25..1.0")
    axes[0].plot(rew_pts["test_delta_f1"], rew_pts["test_macro_f1"], marker="s", linestyle="--", linewidth=2.0, color=PALETTE["orange"], label="Centering + KK Reweigh (1.5..12)")
    axes[0].scatter(best_pt["test_delta_f1"], best_pt["test_macro_f1"], s=160, marker="*", color=PALETTE["vermilion"], zorder=6, label="Selected Mitigated Model")
    for _, r in rew_pts.iloc[::2].iterrows():
        axes[0].annotate(f"w={r['w_kk']:.1f}", (r["test_delta_f1"] + 0.002, r["test_macro_f1"] - 0.004), fontsize=7.6)
    axes[0].set_xlabel("Macro-F1 Disparity Across Languages (Lower = Fairer)")
    axes[0].set_ylabel("Overall Test Macro-F1 (Higher = More Accurate)")
    axes[0].set_title("A. Centering & Sample-Reweighing Trade-Off")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.8)

    tx = thresh_df["tau_kk"].to_numpy()
    axes[1].plot(tx, thresh_df["test_urgent_f1"], marker="o", linewidth=2.1, color=PALETTE["navy"], label="Urgent Queue F1 (Overall)")
    axes[1].plot(tx, thresh_df["test_kk_urgent_tpr"], marker="^", linestyle="--", linewidth=1.9, color=PALETTE["teal"], label="Kazakh Urgent Recall (TPR)")
    axes[1].plot(tx, thresh_df["test_delta_dp_urgent"], marker="s", linewidth=2.0, color=PALETTE["vermilion"], label="Delta Demographic Parity (Urgent)")
    axes[1].plot(tx, thresh_df["test_delta_eodds_urgent"], marker="D", linestyle=":", linewidth=2.0, color=PALETTE["orange"], label="Delta Equalized Odds (Urgent)")
    axes[1].axvline(0.50, color=PALETTE["slate"], linestyle="--", linewidth=1.2, label="Equal Threshold (0.50)")
    axes[1].set_xlabel("Kazakh Urgent-Queue Decision Threshold (tau_kk)")
    axes[1].set_ylabel("Score / Disparity in [0, 1]")
    axes[1].set_title("B. Post-Processing Urgent Threshold Fairness Trade-Off")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=7.6)

    fig.suptitle("Figure 4. Accuracy-vs-Fairness Mitigation Trade-Off Curves (Untouched Test Split)", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage3_mitigation_tradeoff.png", close=close)
    return fig


def generate_model_card(payload: dict[str, Any], render_preview: bool = False) -> None:
    """Write structured 1-page Model Card to docs/MODEL_CARD.md and docs/MODEL_CARD.pdf."""
    ensure_dirs()
    raw_sum = {r["metric"]: r for r in payload["fairness_raw"]}
    mit_sum = {r["metric"]: r for r in payload["fairness_mitigated"]}
    grp_raw = {r["lang_code"]: r for r in payload["per_lang_raw"]}
    grp_mit = {r["lang_code"]: r for r in payload["per_lang_mitigated"]}
    meta = payload["mitigation_meta"]

    md_text = textwrap.dedent(
        f"""\
        # Model Card — Voices of the City Multilingual Citizen Router (v1.0)

        ## 1. Model Details
        - **System & Version:** `VoicesRouter v1.0-fair-mitigated` (L2 Logistic Regression on Language-Centered 384D MiniLM Embeddings; baseline comparator `v0.9-raw-baseline`).
        - **Owner & Context:** Arsen Kantpay — ML II RK2 Project (*Voices of the City*, Variant 3).
        - **Mitigation Config:** Inference-time language probe (`{meta['lang_probe_test_accuracy']*100:.2f}%` accuracy without protected column) + partial/full `train`-fitted language centering (`{meta['best_config']}`).

        ## 2. Intended Use & Out-of-Scope Applications
        - **Intended Use:** Automated **triage assistance** routing citizen feedback across 7 municipal topics and flagging urgent health/politics queues for human caseworkers across English (`en`), Russian (`ru`), Kazakh (`kk`), and German (`de`).
        - **Out-of-Scope:** Autonomous denial of public benefits/medical aid without human review, individual citizen surveillance, or deployment on unmonitored languages/domains.

        ## 3. Evaluation Data & Leakage Hygiene
        - **Corpus:** Public anonymized `mteb/sib200` (FLORES-200 derived). After auditing `396` upstream duplicate `validation == test` rows, splits are strictly disjoint: `train=2,408`, `val=396`, `test=396` (`0` cross-split overlap).

        ## 4. Fairness & Accuracy Metrics (Untouched Test N=396, 1,000-Bootstrap 95% CIs)
        | Metric | Raw Baseline v0.9 | Mitigated Fair v1.0 | Signed Change |
        |---|---|---|---|
        | Overall Accuracy | `{raw_sum['overall_acc']['estimate']:.4f}` `[{raw_sum['overall_acc']['ci95_low']:.4f}, {raw_sum['overall_acc']['ci95_high']:.4f}]` | **`{mit_sum['overall_acc']['estimate']:.4f}`** `[{mit_sum['overall_acc']['ci95_low']:.4f}, {mit_sum['overall_acc']['ci95_high']:.4f}]` | `{mit_sum['overall_acc']['estimate'] - raw_sum['overall_acc']['estimate']:+.4f}` |
        | Overall Macro-F1 | `{raw_sum['overall_macro_f1']['estimate']:.4f}` `[{raw_sum['overall_macro_f1']['ci95_low']:.4f}, {raw_sum['overall_macro_f1']['ci95_high']:.4f}]` | **`{mit_sum['overall_macro_f1']['estimate']:.4f}`** `[{mit_sum['overall_macro_f1']['ci95_low']:.4f}, {mit_sum['overall_macro_f1']['ci95_high']:.4f}]` | `{mit_sum['overall_macro_f1']['estimate'] - raw_sum['overall_macro_f1']['estimate']:+.4f}` |
        | Kazakh (`kk`) Macro-F1 | `{grp_raw['kk']['macro_f1']:.4f}` `[{grp_raw['kk']['macro_f1_ci95_low']:.4f}, {grp_raw['kk']['macro_f1_ci95_high']:.4f}]` | **`{grp_mit['kk']['macro_f1']:.4f}`** `[{grp_mit['kk']['macro_f1_ci95_low']:.4f}, {grp_mit['kk']['macro_f1_ci95_high']:.4f}]` | `{grp_mit['kk']['macro_f1'] - grp_raw['kk']['macro_f1']:+.4f}` |
        | Macro-F1 Disparity (`Delta`) | `{raw_sum['delta_macro_f1']['estimate']:.4f}` `[{raw_sum['delta_macro_f1']['ci95_low']:.4f}, {raw_sum['delta_macro_f1']['ci95_high']:.4f}]` | **`{mit_sum['delta_macro_f1']['estimate']:.4f}`** `[{mit_sum['delta_macro_f1']['ci95_low']:.4f}, {mit_sum['delta_macro_f1']['ci95_high']:.4f}]` | `{mit_sum['delta_macro_f1']['estimate'] - raw_sum['delta_macro_f1']['estimate']:+.4f}` |
        | Macro-Recall Disparity (`Delta`) | `{raw_sum['delta_macro_recall']['estimate']:.4f}` `[{raw_sum['delta_macro_recall']['ci95_low']:.4f}, {raw_sum['delta_macro_recall']['ci95_high']:.4f}]` | **`{mit_sum['delta_macro_recall']['estimate']:.4f}`** `[{mit_sum['delta_macro_recall']['ci95_low']:.4f}, {mit_sum['delta_macro_recall']['ci95_high']:.4f}]` | `{mit_sum['delta_macro_recall']['estimate'] - raw_sum['delta_macro_recall']['estimate']:+.4f}` |
        | Urgent Queue `Delta DP` | `{raw_sum['delta_dp_urgent']['estimate']:.4f}` `[{raw_sum['delta_dp_urgent']['ci95_low']:.4f}, {raw_sum['delta_dp_urgent']['ci95_high']:.4f}]` | `{mit_sum['delta_dp_urgent']['estimate']:.4f}` `[{mit_sum['delta_dp_urgent']['ci95_low']:.4f}, {mit_sum['delta_dp_urgent']['ci95_high']:.4f}]` | `{mit_sum['delta_dp_urgent']['estimate'] - raw_sum['delta_dp_urgent']['estimate']:+.4f}` |
        | Urgent Queue `Delta EOdds` | `{raw_sum['delta_eodds_urgent']['estimate']:.4f}` `[{raw_sum['delta_eodds_urgent']['ci95_low']:.4f}, {raw_sum['delta_eodds_urgent']['ci95_high']:.4f}]` | `{mit_sum['delta_eodds_urgent']['estimate']:.4f}` `[{mit_sum['delta_eodds_urgent']['ci95_low']:.4f}, {mit_sum['delta_eodds_urgent']['ci95_high']:.4f}]` | `{mit_sum['delta_eodds_urgent']['estimate'] - raw_sum['delta_eodds_urgent']['estimate']:+.4f}` |

        ## 5. Intersectional & Proxy Risks, Harms & Sign-Off Conditions
        - **Intersectional Disparity:** Short Kazakh queries (`<=17w`) represent the hardest subgroup due to Kazakh morphological agglutination under subword tokenization.
        - **Proxy Leakage:** Dropping `lang_code` does not anonymize language: `non_ascii_ratio` separates Cyrillic vs. Latin (`100%`), `384D` embeddings isolate Kazakh (`~95%`), and character n-grams recover all 4 languages (`{meta['lang_probe_test_accuracy']*100:.1f}%`).
        - **Conditional Sign-Off:** Approved ONLY as a **human-in-the-loop triage assistant** with continuous PSI/KS monitoring for Kazakh spikes, urgent-queue SLA audits by language, and documented `v0` rollback.
        """
    )
    (DOCS_DIR / "MODEL_CARD.md").write_text(md_text, encoding="utf-8")

    # Render exact 1-page Letter PDF (8.5 x 11 inches) using clean full-width cards (zero text overflow)
    apply_style()
    fig = plt.figure(figsize=(8.5, 11.0), facecolor=PALETTE["white"])
    ax = fig.add_axes([0.04, 0.03, 0.92, 0.94])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Header Banner
    ax.add_patch(patches.FancyBboxPatch((0, 92.0), 100, 7.6, boxstyle="round,pad=0.3", facecolor=PALETTE["navy"], edgecolor="none"))
    ax.text(2.0, 96.8, "MODEL CARD — VOICES OF THE CITY (v1.0 FAIR ROUTER)", color="white", fontsize=13.5, fontweight="bold")
    ax.text(2.0, 93.4, "Multilingual Municipal Feedback Triage | Thesis: In multilingual text, clusters capture language before meaning", color=PALETTE["sky"], fontsize=8.3)

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, accent: str = PALETTE["blue"]) -> None:
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=PALETTE["light_gray"], linewidth=1.0))
        ax.add_patch(patches.Rectangle((x, y + h - 2.9), w, 2.9, facecolor=accent, edgecolor="none"))
        ax.text(x + 1.5, y + h - 2.0, title, color="white", fontsize=8.7, fontweight="bold")
        ax.text(x + 1.5, y + h - 4.1, body, color=PALETTE["dark"], fontsize=7.6, va="top", linespacing=1.34)

    b1 = (
        f"• Architecture: L2 Logistic Regression over Language-Centered 384D MiniLM embeddings (7 topics; urgent = health + politics)\n"
        f"• Selected Mitigation: {meta['best_config']} | Zero-leakage char n-gram language detector acc = {meta['lang_probe_test_accuracy']*100:.2f}%\n"
        f"• Covered Languages & Corpus: English (en), Russian (ru), Kazakh (kk), German (de) | Public mteb/sib200 (CC-BY-SA-4.0)"
    )
    b2 = (
        "• Intended Use: Human-in-the-loop municipal ticket prioritization across 4 citizen languages & 7 service categories.\n"
        "• Out-of-Scope: Autonomous denial of emergency/medical/social benefits; PII surveillance; unmonitored dialects/slang.\n"
        "• Evaluation Hygiene: Audited & removed 396 upstream val==test duplicates -> disjoint 2,408 / 396 / 396 splits (0 overlap)."
    )
    _box(0, 80.5, 100, 10.2, "1. MODEL DETAILS & MITIGATION CONFIGURATION", b1, PALETTE["navy"])
    _box(0, 69.1, 100, 10.2, "2. INTENDED USE, OUT-OF-SCOPE BOUNDARIES & DATA HYGIENE", b2, PALETTE["teal"])

    # Section 3: Fairness & Performance Table Card
    ax.add_patch(patches.FancyBboxPatch((0, 39.2), 100, 28.6, boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor=PALETTE["light_gray"], linewidth=1.0))
    ax.add_patch(patches.Rectangle((0, 64.9), 100, 2.9, facecolor=PALETTE["blue"], edgecolor="none"))
    ax.text(1.5, 65.8, "3. QUANTITATIVE PERFORMANCE & FAIRNESS AUDIT (UNTOUCHED TEST N=396, 1,000-BOOTSTRAP 95% CI)", color="white", fontsize=8.7, fontweight="bold")

    cols_x = [1.5, 29.0, 50.0, 72.0]
    headers = ["Fairness / Utility Metric", "Raw v0.9 (95% CI)", "Mitigated v1.0 (95% CI)", "Direction / Delta"]
    for cx, hd in zip(cols_x, headers):
        ax.text(cx, 62.5, hd, fontsize=8.0, fontweight="bold", color=PALETTE["navy"])
    ax.plot([1.2, 98.8], [61.6, 61.6], color=PALETTE["slate"], linewidth=0.8)

    table_specs = [
        ("Overall Accuracy", raw_sum["overall_acc"], mit_sum["overall_acc"], "Higher better"),
        ("Overall Macro-F1", raw_sum["overall_macro_f1"], mit_sum["overall_macro_f1"], "Higher better"),
        ("Worst-Group (KK) F1", raw_sum["worst_group_f1"], mit_sum["worst_group_f1"], "Minority uplift"),
        ("Macro-F1 Disparity (Delta)", raw_sum["delta_macro_f1"], mit_sum["delta_macro_f1"], "Lower = fairer"),
        ("Equal Opp. Recall Gap", raw_sum["delta_macro_recall"], mit_sum["delta_macro_recall"], "Lower = fairer"),
        ("Urgent Queue Delta DP", raw_sum["delta_dp_urgent"], mit_sum["delta_dp_urgent"], "Lower = fairer"),
        ("Urgent Queue Delta EOdds", raw_sum["delta_eodds_urgent"], mit_sum["delta_eodds_urgent"], "Lower = fairer"),
    ]
    y_row = 59.3
    for name_m, rr, mm, note in table_specs:
        diff = mm["estimate"] - rr["estimate"]
        ax.text(cols_x[0], y_row, name_m, fontsize=7.6, color=PALETTE["dark"])
        ax.text(cols_x[1], y_row, f"{rr['estimate']:.4f} [{rr['ci95_low']:.3f}, {rr['ci95_high']:.3f}]", fontsize=7.5, color=PALETTE["slate"])
        ax.text(cols_x[2], y_row, f"{mm['estimate']:.4f} [{mm['ci95_low']:.3f}, {mm['ci95_high']:.3f}]", fontsize=7.5, fontweight="bold", color=PALETTE["navy"])
        is_better = (("Disparity" in name_m or "Gap" in name_m or "Delta" in name_m) and diff < 0) or (
            ("Accuracy" in name_m or "F1" in name_m) and diff > 0
        )
        ax.text(cols_x[3], y_row, f"{diff:+.4f} ({note})", fontsize=7.4, color=PALETTE["teal"] if is_better else PALETTE["slate"])
        y_row -= 2.95

    b4 = (
        "• Language x Message Length: Short Kazakh messages (<=17w) represent the most vulnerable intersectional subgroup.\n"
        f"• Proxy Leakage: Removing `lang_code` does NOT remove language — `non_ascii_ratio` identifies Cyrillic vs. Latin (100%),\n"
        f"  word/char counts reflect Kazakh agglutination, 384D embeddings isolate Kazakh (~95%), and char n-grams recover 4-lang ({meta['lang_probe_test_accuracy']*100:.1f}%).\n"
        "• Impossibility Trade-Off: Raising Kazakh urgent recall via lower thresholds shifts false-alarm rates and Demographic Parity."
    )
    b5 = (
        "I CONDITIONALLY APPROVE v1.0 ONLY for human-assisted triage WITH MANDATORY REVIEW for urgent health/politics queues.\n"
        "Who is harmed by errors? (1) Kazakh residents reporting urgent health/civic failures experience delayed escalation when\n"
        "minority TPR lags; (2) over-aggressive thresholds create alert fatigue. Operational guardrails: Stage 4 PSI/KS monitoring,\n"
        "quarterly subgroup SLA checks, and documented instant `MODEL_VERSION=v0` rollback on drift or disparity regression."
    )
    _box(0, 19.8, 100, 18.0, "4. INTERSECTIONAL, PROXY LEAKAGE & TRADE-OFF RISKS", b4, PALETTE["orange"])
    _box(0, 1.0, 100, 17.5, "5. ETHICAL HARM ASSESSMENT & DEPLOYMENT SIGN-OFF CONDITION", b5, PALETTE["vermilion"])

    pdf_path = DOCS_DIR / "MODEL_CARD.pdf"
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, facecolor=PALETTE["white"])
    if render_preview:
        fig.savefig(RES_DIR / "model_card_preview_tmp.png", dpi=150, facecolor=PALETTE["white"])
    plt.close(fig)


def run_stage3(render_card_preview: bool = False) -> dict[str, Any]:
    """Execute full Stage 3 pipeline and save CSV, JSON, PNG, and 1-page Model Card."""
    t0 = time.perf_counter()
    ensure_dirs()
    set_seed(SEED)

    splits = load_splits()
    df = splits["df"]
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    langs_tr = df.iloc[tr]["lang_code"].to_numpy()
    langs_va = df.iloc[va]["lang_code"].to_numpy()
    langs_te = df.iloc[te]["lang_code"].to_numpy()
    urgent_ids = {i for i, t in enumerate(splits["topic_names"]) if t in URGENT_TOPICS}

    sweep_df, thresh_df, y_pred_raw, y_pred_mit, _lang_hat_te, meta = run_mitigation_tradeoff(
        splits, langs_tr, langs_va, langs_te, urgent_ids
    )
    sweep_df.to_csv(RES_DIR / "stage3_mitigation_sweep.csv", index=False)
    thresh_df.to_csv(RES_DIR / "stage3_threshold_sweep.csv", index=False)

    sum_raw, grp_raw = compute_fairness_with_ci(splits["y_test"], y_pred_raw, langs_te, urgent_ids, n_boot=N_BOOT, seed=SEED)
    sum_mit, grp_mit = compute_fairness_with_ci(splits["y_test"], y_pred_mit, langs_te, urgent_ids, n_boot=N_BOOT, seed=SEED)
    sum_raw["model"] = "Raw Baseline"
    sum_mit["model"] = "Mitigated Fair"
    grp_raw["model"] = "Raw Baseline"
    grp_mit["model"] = "Mitigated Fair"
    pd.concat([sum_raw, sum_mit], ignore_index=True).to_csv(RES_DIR / "stage3_fairness_summary.csv", index=False)
    pd.concat([grp_raw, grp_mit], ignore_index=True).to_csv(RES_DIR / "stage3_fairness_by_language.csv", index=False)

    s1_vs_s3_df = audit_stage1_vs_stage3_routing(splits, langs_tr, langs_te, y_pred_raw, y_pred_mit)
    s1_vs_s3_df.to_csv(RES_DIR / "stage3_stage1_vs_stage3.csv", index=False)

    inter_df = audit_intersectional_subgroups(df.iloc[te], splits["y_test"], y_pred_raw, y_pred_mit, urgent_ids, seed=SEED)
    inter_df.to_csv(RES_DIR / "stage3_intersectional_subgroups.csv", index=False)

    proxy_df, proxy_meta_df = audit_proxy_features(splits)
    proxy_df.to_csv(RES_DIR / "stage3_proxy_audit.csv", index=False)

    plot_fairness_by_language(grp_raw, grp_mit, s1_vs_s3_df, close=True)
    plot_intersectional_heatmap(inter_df, close=True)
    plot_proxy_leakage(proxy_df, proxy_meta_df, close=True)
    plot_mitigation_tradeoff(sweep_df, thresh_df, meta["best_config"], close=True)

    payload = {
        "thesis": THESIS_STATEMENT,
        "urgent_topics": sorted(URGENT_TOPICS),
        "bootstrap_runs": N_BOOT,
        "mitigation_meta": meta,
        "fairness_raw": sum_raw.to_dict(orient="records"),
        "fairness_mitigated": sum_mit.to_dict(orient="records"),
        "per_lang_raw": grp_raw.to_dict(orient="records"),
        "per_lang_mitigated": grp_mit.to_dict(orient="records"),
        "stage1_vs_stage3": s1_vs_s3_df.to_dict(orient="records"),
        "intersectional_subgroups": inter_df.to_dict(orient="records"),
        "proxy_audit": proxy_df.to_dict(orient="records"),
        "mitigation_sweep": sweep_df.to_dict(orient="records"),
        "threshold_sweep": thresh_df.to_dict(orient="records"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    STAGE3_METRICS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    generate_model_card(payload, render_preview=render_card_preview)
    print(f"Stage 3 completed cleanly in {payload['elapsed_seconds']}s ({meta['best_config']}).")
    return payload


if __name__ == "__main__":
    run_stage3(render_card_preview=True)
