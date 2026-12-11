"""Stage 2: Generative Models — Beta-cVAE, cWGAN-GP, Mode Collapse, TSTR & Privacy Audit.

Implements all Stage 2 requirements for Voices of the City with mean +/- std over
5 deterministic seeds (SEEDS_5) and strict train/val/test separation:
    1. Topic-conditioned Beta-VAE across 7 regularization strengths (beta sweep).
    2. Latent-space PCA visualization & semantic interpolation paths (retrieved real texts).
    3. Topic-conditioned WGAN-GP (LayerNorm Critic, gradient penalty, Adam 0.0/0.9).
    4. Quantitative generative quality (FED, multi-scale MMD^2, k-NN Precision & Recall).
    5. Concrete mode-collapse diagnostics (pairwise cosine, unique 1-NN, spectral rank,
       topic & language entropy across en/ru/kk/de).
    6. Downstream utility via TSTR and TR+S augmentation (overall & per language).
    7. Unbiased nearest-neighbour privacy audit (size-matched DCR, NNDR, holdout share)
       plus real sentence retrieval across all 7 topics.

Usage:
    python -m src.stage2_generative
"""

from __future__ import annotations

import json
import math
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import normalize

from src.config import (
    DATASET_CSV,
    EMBEDDINGS_NPY,
    LANG_COLORS,
    MODELS_DIR,
    OKABE_CYCLE,
    PALETTE,
    RES_DIR,
    SEED,
    SEEDS_5,
    STAGE2_METRICS_JSON,
    THESIS_STATEMENT,
    apply_style,
    ensure_dirs,
    save_fig,
    set_seed,
)

BETAS_SWEEP: list[float] = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
BETA_SELECT_CANDIDATES: set[float] = {0.1, 0.5, 1.0, 2.0}
LANG_ORDER: list[str] = ["en", "ru", "kk", "de"]
RECON_SCALE: float = 50.0  # Equivalent to sigma^2 = 0.01 Gaussian observation scale


def set_torch_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    set_seed(seed)
    torch.manual_seed(seed)


def _one_hot(labels: np.ndarray, num_classes: int = 7) -> torch.Tensor:
    """Convert integer class array into float32 one-hot tensor."""
    idx_t = torch.tensor(np.asarray(labels, dtype=np.int64), dtype=torch.long)
    return F.one_hot(idx_t, num_classes=num_classes).float()


def load_splits() -> dict[str, Any]:
    """Load dataset CSV, L2 embeddings, and strictly disjoint train/val/test split arrays.

    Upstream mteb/sib200 validation and test splits share identical 396 texts; to preserve an
    untouched held-out test split and zero validation/test leakage, duplicated validation rows
    are discarded and a stratified 99-parallel-group (396-row) validation set is carved from train.
    """
    if not DATASET_CSV.exists() or not EMBEDDINGS_NPY.exists():
        raise FileNotFoundError("Run `python -m src.data_prep` first to generate corpus and embeddings.")
    df = pd.read_csv(DATASET_CSV)
    X = np.ascontiguousarray(normalize(np.load(EMBEDDINGS_NPY).astype(np.float32), norm="l2").astype(np.float32))
    if len(df) != len(X):
        raise ValueError(f"Row mismatch: csv={len(df)} vs embeddings={len(X)}")

    topic_map = df[["topic_id", "topic"]].drop_duplicates().sort_values("topic_id")
    topic_names = topic_map["topic"].tolist()

    splits_per_pg = df.groupby("parallel_group")["split"].nunique()
    if not (splits_per_pg == 1).all():
        raise ValueError("Parallel-group leakage detected across raw dataset splits!")

    raw_val_texts = set(df.loc[df["split"] == "validation", "text"])
    raw_test_texts = set(df.loc[df["split"] == "test", "text"])
    dup_val_test_count = len(raw_val_texts & raw_test_texts)

    test_idx = np.where((df["split"] == "test").to_numpy())[0]
    raw_train = df[df["split"] == "train"]

    # Deterministic topic-stratified selection of 99 parallel groups (396 rows) for validation
    pg_topics = raw_train.groupby("parallel_group", sort=True)["topic_id"].first()
    rng = np.random.default_rng(SEED)
    val_groups: list[str] = []
    target_val_groups = 99
    topic_counts = pg_topics.value_counts().sort_index()
    exact_alloc = topic_counts / topic_counts.sum() * target_val_groups
    alloc = np.floor(exact_alloc).astype(int)
    rem = target_val_groups - int(alloc.sum())
    if rem > 0:
        frac_order = np.argsort(-(exact_alloc - alloc).to_numpy())
        for idx_t in frac_order[:rem]:
            alloc.iloc[idx_t] += 1

    for tid, n_pick in alloc.items():
        grp_pool = pg_topics[pg_topics == tid].index.to_numpy()
        chosen = rng.choice(grp_pool, size=int(n_pick), replace=False)
        val_groups.extend(chosen.tolist())

    val_group_set = set(val_groups)
    val_mask_in_train = raw_train["parallel_group"].isin(val_group_set).to_numpy()
    raw_train_pos = raw_train.index.to_numpy()
    val_idx = np.sort(raw_train_pos[val_mask_in_train])
    train_idx = np.sort(raw_train_pos[~val_mask_in_train])

    tr_txt = set(df.iloc[train_idx]["text"])
    va_txt = set(df.iloc[val_idx]["text"])
    te_txt = set(df.iloc[test_idx]["text"])
    if (tr_txt & va_txt) or (tr_txt & te_txt) or (va_txt & te_txt):
        raise ValueError("Text overlap detected between disjoint train/validation/test splits!")

    unique_idx = np.sort(np.concatenate([train_idx, val_idx, test_idx]))
    split_audit = {
        "upstream_duplicate_val_test_texts": int(dup_val_test_count),
        "train_n": int(len(train_idx)),
        "val_n": int(len(val_idx)),
        "test_n": int(len(test_idx)),
        "unique_total_n": int(len(unique_idx)),
        "overlap_train_val": int(len(tr_txt & va_txt)),
        "overlap_train_test": int(len(tr_txt & te_txt)),
        "overlap_val_test": int(len(va_txt & te_txt)),
    }

    return {
        "df": df,
        "X": X,
        "y_topic": np.ascontiguousarray(df["topic_id"].to_numpy(dtype=np.int64, copy=True)),
        "topic_names": topic_names,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "unique_idx": unique_idx,
        "split_audit": split_audit,
        "X_train": np.ascontiguousarray(X[train_idx]),
        "y_train": np.ascontiguousarray(df.iloc[train_idx]["topic_id"].to_numpy(dtype=np.int64, copy=True)),
        "X_val": np.ascontiguousarray(X[val_idx]),
        "y_val": np.ascontiguousarray(df.iloc[val_idx]["topic_id"].to_numpy(dtype=np.int64, copy=True)),
        "X_test": np.ascontiguousarray(X[test_idx]),
        "y_test": np.ascontiguousarray(df.iloc[test_idx]["topic_id"].to_numpy(dtype=np.int64, copy=True)),
    }


# ---------------------------------------------------------------------------
# Generative Architectures (Topic-Conditioned Beta-VAE & cWGAN-GP)
# ---------------------------------------------------------------------------


class BetaCVAE(nn.Module):
    """Topic-conditioned Variational Autoencoder outputting L2-normalized embeddings."""

    def __init__(self, x_dim: int = 384, num_classes: int = 7, latent_dim: int = 16) -> None:
        super().__init__()
        self.x_dim = x_dim
        self.num_classes = num_classes
        self.latent_dim = latent_dim

        self.encoder = nn.Sequential(
            nn.Linear(x_dim + num_classes, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + num_classes, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, x_dim),
        )

    def encode(self, x: torch.Tensor, c_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(torch.cat([x, c_oh], dim=-1))
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-8.0, max=4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, c_oh: torch.Tensor) -> torch.Tensor:
        raw = self.decoder(torch.cat([z, c_oh], dim=-1))
        return F.normalize(raw, p=2, dim=-1)

    def forward(self, x: torch.Tensor, c_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x, c_oh)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, c_oh)
        return x_hat, mu, logvar


class CWGANGenerator(nn.Module):
    """Topic-conditioned WGAN-GP generator mapping Gaussian noise + class to S^{383}."""

    def __init__(self, z_dim: int = 32, num_classes: int = 7, x_dim: int = 384) -> None:
        super().__init__()
        self.z_dim = z_dim
        self.num_classes = num_classes
        self.x_dim = x_dim
        self.net = nn.Sequential(
            nn.Linear(z_dim + num_classes, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, x_dim),
        )

    def forward(self, z: torch.Tensor, c_oh: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(torch.cat([z, c_oh], dim=-1)), p=2, dim=-1)


class CWGANCritic(nn.Module):
    """WGAN-GP Critic using LayerNorm only (never BatchNorm) for valid gradient penalty."""

    def __init__(self, x_dim: int = 384, num_classes: int = 7) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + num_classes, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor, c_oh: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, c_oh], dim=-1))


def train_beta_cvae(
    X_train: np.ndarray,
    y_train: np.ndarray,
    beta: float,
    seed: int,
    epochs: int = 50,
    batch_size: int = 512,
    lr: float = 3.5e-3,
) -> BetaCVAE:
    """Train topic-conditioned Beta-VAE deterministically on training embeddings."""
    set_torch_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    X_t = torch.from_numpy(X_train)
    C_t = _one_hot(y_train, num_classes=7)
    n = X_t.size(0)

    model = BetaCVAE(x_dim=X_train.shape[1], num_classes=7, latent_dim=16)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, cb = X_t[idx], C_t[idx]
            x_hat, mu, logvar = model(xb, cb)
            recon_sum = ((x_hat - xb) ** 2).sum(dim=1).mean()
            kl = (-0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
            loss = RECON_SCALE * recon_sum + beta * kl

            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    return model


@torch.no_grad()
def encode_cvae(model: BetaCVAE, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return posterior mean and log-variance arrays from a trained BetaCVAE."""
    model.eval()
    mu, logvar = model.encode(torch.from_numpy(X), _one_hot(y, num_classes=7))
    return mu.numpy().astype(np.float32), logvar.numpy().astype(np.float32)


@torch.no_grad()
def sample_cvae(model: BetaCVAE, y_cond: np.ndarray, seed: int) -> np.ndarray:
    """Generate unit-normalized embeddings from BetaCVAE prior z ~ N(0, I)."""
    model.eval()
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((len(y_cond), model.latent_dim), generator=gen)
    c_oh = _one_hot(y_cond, num_classes=model.num_classes)
    return model.decode(z, c_oh).numpy().astype(np.float32)


def _gradient_penalty(
    critic: CWGANCritic,
    real_x: torch.Tensor,
    fake_x: torch.Tensor,
    cond_oh: torch.Tensor,
) -> torch.Tensor:
    """Compute two-sided gradient penalty around 1.0 along linear interpolants."""
    alpha = torch.rand(real_x.size(0), 1, device=real_x.device)
    interp = (alpha * real_x + (1.0 - alpha) * fake_x).requires_grad_(True)
    d_interp = critic(interp, cond_oh)
    grads = torch.autograd.grad(
        outputs=d_interp,
        inputs=interp,
        grad_outputs=torch.ones_like(d_interp),
        create_graph=True,
        retain_graph=True,
    )[0]
    grad_norm = grads.view(grads.size(0), -1).norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


def train_cwgan_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
    epochs: int = 200,
    batch_size: int = 256,
    n_critic: int = 3,
    lr: float = 3e-4,
    lambda_gp: float = 10.0,
) -> tuple[CWGANGenerator, CWGANCritic, pd.DataFrame]:
    """Train topic-conditioned WGAN-GP with LayerNorm Critic and Adam(betas=(0.0, 0.9))."""
    set_torch_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    X_t = torch.from_numpy(X_train)
    C_t = _one_hot(y_train, num_classes=7)
    n = X_t.size(0)

    G = CWGANGenerator(z_dim=32, num_classes=7, x_dim=X_train.shape[1])
    D = CWGANCritic(x_dim=X_train.shape[1], num_classes=7)
    opt_G = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.0, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.0, 0.9))

    history = []
    step_counter = 0
    for ep in range(1, epochs + 1):
        perm = torch.randperm(n, generator=gen)
        w_dists, c_losses, g_losses, gps = [], [], [], []
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            xb, cb = X_t[idx], C_t[idx]
            bsz = xb.size(0)

            z = torch.randn((bsz, G.z_dim), generator=gen)
            with torch.no_grad():
                fake_x = G(z, cb)

            c_real = D(xb, cb).mean()
            c_fake = D(fake_x, cb).mean()
            gp = _gradient_penalty(D, xb, fake_x, cb)
            w_dist = c_real - c_fake
            loss_D = -w_dist + lambda_gp * gp

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

            w_dists.append(float(w_dist.item()))
            c_losses.append(float(loss_D.item()))
            gps.append(float(gp.item()))
            step_counter += 1

            if step_counter % n_critic == 0:
                z_g = torch.randn((bsz, G.z_dim), generator=gen)
                gen_x = G(z_g, cb)
                loss_G = -D(gen_x, cb).mean()
                opt_G.zero_grad()
                loss_G.backward()
                opt_G.step()
                g_losses.append(float(loss_G.item()))

        history.append(
            {
                "epoch": ep,
                "w_distance": float(np.mean(w_dists)),
                "critic_loss": float(np.mean(c_losses)),
                "gen_loss": float(np.mean(g_losses)) if g_losses else 0.0,
                "grad_penalty": float(np.mean(gps)),
            }
        )

    G.eval()
    D.eval()
    return G, D, pd.DataFrame(history)


@torch.no_grad()
def sample_cwgan(generator: CWGANGenerator, y_cond: np.ndarray, seed: int) -> np.ndarray:
    """Generate unit-normalized embeddings from cWGAN-GP."""
    generator.eval()
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn((len(y_cond), generator.z_dim), generator=gen)
    c_oh = _one_hot(y_cond, num_classes=generator.num_classes)
    return generator(z, c_oh).numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Quantitative Quality, Mode-Collapse, TSTR & Privacy Metrics
# ---------------------------------------------------------------------------


def frechet_distance(X_real: np.ndarray, X_fake: np.ndarray, eps: float = 1e-6) -> float:
    """Compute exact symmetric Frechet Embedding Distance (FED) without complex residuals."""
    r = X_real.astype(np.float64)
    f = X_fake.astype(np.float64)
    mu1, mu2 = r.mean(axis=0), f.mean(axis=0)
    c1 = np.cov(r, rowvar=False) + eps * np.eye(r.shape[1])
    c2 = np.cov(f, rowvar=False) + eps * np.eye(f.shape[1])

    evals1, evecs1 = np.linalg.eigh(c1)
    evals1 = np.maximum(evals1, 0.0)
    sqrt_c1 = (evecs1 * np.sqrt(evals1)) @ evecs1.T

    prod = sqrt_c1 @ c2 @ sqrt_c1
    prod = 0.5 * (prod + prod.T)
    evals_p, _ = np.linalg.eigh(prod)
    evals_p = np.maximum(evals_p, 0.0)
    tr_covmean = float(np.sum(np.sqrt(evals_p)))

    diff = mu1 - mu2
    return max(0.0, float(diff @ diff + np.trace(c1) + np.trace(c2) - 2.0 * tr_covmean))


def mmd_rbf_squared(X_real: np.ndarray, X_fake: np.ndarray, gammas: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)) -> float:
    """Unbiased multi-scale RBF Maximum Mean Discrepancy (MMD^2)."""
    r = X_real.astype(np.float64)
    f = X_fake.astype(np.float64)
    n, m = len(r), len(f)

    # Unit vectors simplify squared Euclidean distance to 2 - 2 * dot
    d2_rr = np.maximum(2.0 - 2.0 * (r @ r.T), 0.0)
    d2_ff = np.maximum(2.0 - 2.0 * (f @ f.T), 0.0)
    d2_rf = np.maximum(2.0 - 2.0 * (r @ f.T), 0.0)

    mmds = []
    for g in gammas:
        k_rr = np.exp(-g * d2_rr)
        k_ff = np.exp(-g * d2_ff)
        k_rf = np.exp(-g * d2_rf)
        sum_rr = (k_rr.sum() - np.trace(k_rr)) / (n * (n - 1))
        sum_ff = (k_ff.sum() - np.trace(k_ff)) / (m * (m - 1))
        sum_rf = k_rf.mean()
        mmds.append(sum_rr + sum_ff - 2.0 * sum_rf)
    return float(np.mean(mmds))


def precision_recall_knn(X_real: np.ndarray, X_fake: np.ndarray, k: int = 5) -> tuple[float, float]:
    """Improved k-NN Precision & Recall (Coverage) on unit-sphere Euclidean distances."""
    r = X_real.astype(np.float64)
    f = X_fake.astype(np.float64)

    d2_rr = np.maximum(2.0 - 2.0 * (r @ r.T), 0.0)
    np.fill_diagonal(d2_rr, np.inf)
    radii_r = np.partition(d2_rr, kth=k - 1, axis=1)[:, k - 1]

    d2_ff = np.maximum(2.0 - 2.0 * (f @ f.T), 0.0)
    np.fill_diagonal(d2_ff, np.inf)
    radii_f = np.partition(d2_ff, kth=k - 1, axis=1)[:, k - 1]

    d2_fr = np.maximum(2.0 - 2.0 * (f @ r.T), 0.0)
    precision = float(np.mean(np.any(d2_fr <= radii_r[None, :], axis=1)))
    recall = float(np.mean(np.any(d2_fr.T <= radii_f[None, :], axis=1)))
    return precision, recall


def pairwise_cosine_stats(X: np.ndarray) -> tuple[float, float]:
    """Return mean and p95 off-diagonal pairwise cosine similarity (mode-collapse check)."""
    cos = X @ X.T
    tri = cos[np.triu_indices(len(X), k=1)]
    return float(np.mean(tri)), float(np.percentile(tri, 95))


def effective_spectral_rank(X: np.ndarray) -> float:
    """Exponential entropy of centered singular value spectrum (detects dim collapse)."""
    Xc = X.astype(np.float64) - X.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(Xc, full_matrices=False)
    p = s / np.sum(s)
    p = p[p > 1e-12]
    return float(np.exp(-np.sum(p * np.log(p))))


def unique_nn_ratio(X_ref: np.ndarray, X_query: np.ndarray) -> float:
    """Fraction of unique reference points retrieved as 1-NN across query embeddings."""
    sims = X_query @ X_ref.T
    nn_idx = np.argmax(sims, axis=1)
    return float(len(np.unique(nn_idx)) / len(X_query))


def _norm_entropy(labels: np.ndarray, num_classes: int) -> float:
    """Normalized Shannon entropy in [0, 1]; 1 = uniform coverage, 0 = single-mode collapse."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    probs = counts / np.sum(counts)
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)) / math.log(num_classes))


# ---------------------------------------------------------------------------
# Stage 2 Experimental Routines
# ---------------------------------------------------------------------------


def run_beta_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[pd.DataFrame, float, dict[int, BetaCVAE]]:
    """Run beta regularization sweep over SEEDS_5 and pick best beta strictly on validation."""
    rows = []
    models_by_beta: dict[float, dict[int, BetaCVAE]] = {}
    for beta in BETAS_SWEEP:
        val_rcos, test_rcos, val_kls, act_units = [], [], [], []
        val_feds, test_feds, val_tstr = [], [], []
        models_by_beta[beta] = {}
        for s in SEEDS_5:
            model = train_beta_cvae(X_train, y_train, beta=beta, seed=s)
            models_by_beta[beta][s] = model

            with torch.no_grad():
                mu_v, logvar_v = model.encode(torch.from_numpy(X_val), _one_hot(y_val, 7))
                xhat_v = model.decode(mu_v, _one_hot(y_val, 7)).numpy()
                mu_t, _ = model.encode(torch.from_numpy(X_test), _one_hot(y_test, 7))
                xhat_t = model.decode(mu_t, _one_hot(y_test, 7)).numpy()

            val_rcos.append(float(np.mean(np.sum(xhat_v * X_val, axis=1))))
            test_rcos.append(float(np.mean(np.sum(xhat_t * X_test, axis=1))))
            kl_v = (-0.5 * (1.0 + logvar_v - mu_v.pow(2) - logvar_v.exp()).sum(dim=1)).mean().item()
            val_kls.append(float(kl_v))
            act_units.append(int((mu_v.numpy().var(axis=0) > 0.01).sum()))

            X_syn_tr = sample_cvae(model, y_train, seed=s + 1000)
            X_syn_v = sample_cvae(model, y_val, seed=s + 2000)
            X_syn_te = sample_cvae(model, y_test, seed=s + 3000)
            val_feds.append(frechet_distance(X_val, X_syn_v))
            test_feds.append(frechet_distance(X_test, X_syn_te))

            clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED)
            clf.fit(X_syn_tr, y_train)
            preds_val = clf.predict(X_val)
            val_tstr.append(float(f1_score(y_val, preds_val, average="macro")))

        rows.append(
            {
                "beta": beta,
                "val_recon_cos_mean": round(float(np.mean(val_rcos)), 4),
                "val_recon_cos_std": round(float(np.std(val_rcos)), 4),
                "test_recon_cos_mean": round(float(np.mean(test_rcos)), 4),
                "val_kl_mean": round(float(np.mean(val_kls)), 4),
                "val_kl_std": round(float(np.std(val_kls)), 4),
                "active_units_mean": round(float(np.mean(act_units)), 2),
                "active_units_std": round(float(np.std(act_units)), 2),
                "val_fed_mean": round(float(np.mean(val_feds)), 4),
                "val_fed_std": round(float(np.std(val_feds)), 4),
                "test_fed_mean": round(float(np.mean(test_feds)), 4),
                "val_tstr_f1_mean": round(float(np.mean(val_tstr)), 4),
                "val_tstr_f1_std": round(float(np.std(val_tstr)), 4),
            }
        )

    beta_df = pd.DataFrame(rows)
    cand = beta_df[beta_df["beta"].isin(BETA_SELECT_CANDIDATES)].copy()
    cand["val_score"] = cand["val_tstr_f1_mean"] - 0.5 * cand["val_fed_mean"]
    best_beta = float(cand.sort_values("val_score", ascending=False).iloc[0]["beta"])
    return beta_df, best_beta, models_by_beta[best_beta]


def train_models_across_seeds(
    X_train: np.ndarray,
    y_train: np.ndarray,
    best_beta: float,
    precomputed_cvae: dict[int, BetaCVAE] | None = None,
) -> tuple[dict[int, BetaCVAE], dict[int, CWGANGenerator], pd.DataFrame]:
    """Train or reuse 5-seed Beta-cVAE and train 5-seed cWGAN-GP; persist seed=42 weights."""
    ensure_dirs()
    cvae_models: dict[int, BetaCVAE] = {}
    wgan_models: dict[int, CWGANGenerator] = {}
    wgan_history_seed42 = pd.DataFrame()

    for s in SEEDS_5:
        if precomputed_cvae is not None and s in precomputed_cvae:
            cvae = precomputed_cvae[s]
        else:
            cvae = train_beta_cvae(X_train, y_train, beta=best_beta, seed=s)
        cvae_models[s] = cvae

        G, D, hist = train_cwgan_gp(X_train, y_train, seed=s)
        wgan_models[s] = G
        if s == SEED:
            wgan_history_seed42 = hist
            torch.save({"beta": best_beta, "state_dict": cvae.state_dict()}, MODELS_DIR / "stage2_beta_cvae_seed42.pt")
            torch.save(
                {"generator": G.state_dict(), "critic": D.state_dict()},
                MODELS_DIR / "stage2_cwgan_gp_seed42.pt",
            )

    return cvae_models, wgan_models, wgan_history_seed42


def evaluate_quality_and_collapse(
    df: pd.DataFrame,
    splits: dict[str, Any],
    cvae_models: dict[int, BetaCVAE],
    wgan_models: dict[int, CWGANGenerator],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit generative quality, mode collapse, topic fidelity & language coverage at N=396."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, X_test, y_te_lbl = splits["X_val"], splits["X_test"], splits["y_test"]

    y_lang_train = df.iloc[splits["train_idx"]]["lang_code"].map({lg: i for i, lg in enumerate(LANG_ORDER)}).to_numpy()
    topic_clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(X_train, y_train)
    lang_clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(X_train, y_lang_train)

    def _audit_single(X_syn: np.ndarray, y_syn: np.ndarray) -> dict[str, Any]:
        fed = frechet_distance(X_test, X_syn)
        mmd2 = mmd_rbf_squared(X_test, X_syn)
        prec, rec = precision_recall_knn(X_test, X_syn, k=5)
        cos_mean, cos_p95 = pairwise_cosine_stats(X_syn)
        s_rank = effective_spectral_rank(X_syn)
        u_nn = unique_nn_ratio(X_train, X_syn)

        pred_t = topic_clf.predict(X_syn)
        pred_l = lang_clf.predict(X_syn)
        t_acc = float(accuracy_score(y_syn, pred_t))
        t_ent = _norm_entropy(pred_t, 7)
        l_ent = _norm_entropy(pred_l, 4)
        l_shares = {lg: float((pred_l == i).mean() * 100.0) for i, lg in enumerate(LANG_ORDER)}
        return {
            "fed": fed,
            "mmd2": mmd2,
            "precision": prec,
            "recall": rec,
            "pair_cos_mean": cos_mean,
            "pair_cos_p95": cos_p95,
            "spectral_rank": s_rank,
            "unique_nn_ratio": u_nn,
            "cond_topic_acc": t_acc,
            "topic_entropy": t_ent,
            "lang_entropy": l_ent,
            "shares": l_shares,
        }

    # Baseline noise floor: Real Validation (396) vs Real Test (396)
    base_res = _audit_single(X_val, splits["y_val"])
    quality_rows = []
    lang_rows = []

    def _pack_row(name: str, res_list: list[dict[str, Any]]) -> None:
        qrow: dict[str, Any] = {"model": name, "n_samples": len(X_test)}
        for key in (
            "fed",
            "mmd2",
            "precision",
            "recall",
            "pair_cos_mean",
            "pair_cos_p95",
            "spectral_rank",
            "unique_nn_ratio",
            "cond_topic_acc",
            "topic_entropy",
            "lang_entropy",
        ):
            arr = np.asarray([r[key] for r in res_list], dtype=float)
            qrow[f"{key}_mean"] = round(float(arr.mean()), 4)
            qrow[f"{key}_std"] = round(float(arr.std()), 4)
        quality_rows.append(qrow)

        for lg in LANG_ORDER:
            arr_s = np.asarray([r["shares"][lg] for r in res_list], dtype=float)
            lang_rows.append(
                {
                    "model": name,
                    "lang_code": lg,
                    "share_pct_mean": round(float(arr_s.mean()), 2),
                    "share_pct_std": round(float(arr_s.std()), 2),
                }
            )

    _pack_row("Real Val vs Real Test (Baseline)", [base_res])

    cvae_res = [_audit_single(sample_cvae(cvae_models[s], y_te_lbl, seed=s + 4000), y_te_lbl) for s in SEEDS_5]
    wgan_res = [_audit_single(sample_cwgan(wgan_models[s], y_te_lbl, seed=s + 4000), y_te_lbl) for s in SEEDS_5]
    _pack_row("Beta-cVAE (Best Beta)", cvae_res)
    _pack_row("cWGAN-GP", wgan_res)

    return pd.DataFrame(quality_rows), pd.DataFrame(lang_rows)


def evaluate_tstr_and_augmentation(
    df: pd.DataFrame,
    splits: dict[str, Any],
    cvae_models: dict[int, BetaCVAE],
    wgan_models: dict[int, CWGANGenerator],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate TRTR baseline (with 95% test bootstrap CI), TSTR, and TR+S overall and per language."""
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    test_langs = df.iloc[splits["test_idx"]]["lang_code"].to_numpy()

    clf_real = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(X_train, y_train)
    pred_real = clf_real.predict(X_test)
    trtr_acc = float(accuracy_score(y_test, pred_real))
    trtr_f1 = float(f1_score(y_test, pred_real, average="macro"))

    rng = np.random.default_rng(SEED)
    boot_f1 = []
    for _ in range(200):
        bi = rng.integers(0, len(y_test), size=len(y_test))
        boot_f1.append(float(f1_score(y_test[bi], pred_real[bi], average="macro")))
    trtr_ci_low, trtr_ci_high = np.percentile(boot_f1, [2.5, 97.5])

    regimes = [
        ("TRTR (Real Train Only)", "real", 0.0),
        ("TSTR (Beta-cVAE Only)", "cvae", 0.0),
        ("TSTR (cWGAN-GP Only)", "wgan", 0.0),
        ("TR+S (Real + 50% Beta-cVAE)", "cvae_aug", 0.5),
        ("TR+S (Real + 50% cWGAN-GP)", "wgan_aug", 0.5),
    ]

    overall_rows = []
    lang_rows = []

    for label, kind, aug_frac in regimes:
        accs, f1s = [], []
        lang_f1s: dict[str, list[float]] = {lg: [] for lg in LANG_ORDER}

        if kind == "real":
            accs.append(trtr_acc)
            f1s.append(trtr_f1)
            for lg in LANG_ORDER:
                m = test_langs == lg
                lang_f1s[lg].append(float(f1_score(y_test[m], pred_real[m], average="macro")))
        else:
            for s in SEEDS_5:
                if "cvae" in kind:
                    X_syn = sample_cvae(cvae_models[s], y_train, seed=s + 5000)
                else:
                    X_syn = sample_cwgan(wgan_models[s], y_train, seed=s + 5000)

                if aug_frac > 0:
                    r_sub = np.random.default_rng(s + 5500)
                    k_aug = int(round(aug_frac * len(y_train)))
                    idx_a = r_sub.choice(len(y_train), size=k_aug, replace=False)
                    X_fit = np.vstack([X_train, X_syn[idx_a]])
                    y_fit = np.concatenate([y_train, y_train[idx_a]])
                else:
                    X_fit, y_fit = X_syn, y_train

                clf = LogisticRegression(C=2.0, max_iter=300, tol=1e-3, random_state=SEED).fit(X_fit, y_fit)
                pred = clf.predict(X_test)
                accs.append(float(accuracy_score(y_test, pred)))
                f1s.append(float(f1_score(y_test, pred, average="macro")))
                for lg in LANG_ORDER:
                    m = test_langs == lg
                    lang_f1s[lg].append(float(f1_score(y_test[m], pred[m], average="macro")))

        f1_arr = np.asarray(f1s, dtype=float)
        acc_arr = np.asarray(accs, dtype=float)
        row: dict[str, Any] = {
            "regime": label,
            "accuracy_mean": round(float(acc_arr.mean()), 4),
            "accuracy_std": round(float(acc_arr.std()), 4),
            "macro_f1_mean": round(float(f1_arr.mean()), 4),
            "macro_f1_std": round(float(f1_arr.std()), 4),
            "delta_f1_vs_trtr": round(float(f1_arr.mean() - trtr_f1), 4),
            "trtr_boot_ci95": f"[{trtr_ci_low:.4f}, {trtr_ci_high:.4f}]" if kind == "real" else "",
        }
        overall_rows.append(row)

        for lg in LANG_ORDER:
            arr_l = np.asarray(lang_f1s[lg], dtype=float)
            lang_rows.append(
                {
                    "regime": label,
                    "lang_code": lg,
                    "macro_f1_mean": round(float(arr_l.mean()), 4),
                    "macro_f1_std": round(float(arr_l.std()), 4),
                }
            )

    return pd.DataFrame(overall_rows), pd.DataFrame(lang_rows)


def evaluate_privacy_and_retrieval(
    df: pd.DataFrame,
    splits: dict[str, Any],
    cvae_models: dict[int, BetaCVAE],
    wgan_models: dict[int, CWGANGenerator],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Measure nearest-neighbour DCR, NNDR, unbiased holdout share & retrieve nearest real texts."""
    X_raw = splits["X"]
    unique_idx = splits["unique_idx"]
    X_pool = X_raw[unique_idx]
    df_pool = df.iloc[unique_idx].reset_index(drop=True)

    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, X_test = splits["X_val"], splits["X_test"]
    rng = np.random.default_rng(SEED)

    # Size-matched 396-sample train subset (matches test size for unbiased distance comparison)
    train_396_idx = np.sort(rng.choice(len(X_train), size=len(X_test), replace=False))
    X_train_396 = X_train[train_396_idx]
    topic_names = splits["topic_names"]

    def _dcr_nndr_stats(X_q: np.ndarray) -> dict[str, Any]:
        # Full train DCR + NNDR
        sims_full = X_q @ X_train.T
        top2 = np.partition(sims_full, kth=-2, axis=1)[:, -2:]
        cos1 = np.clip(top2[:, 1], -1.0, 1.0)
        cos2 = np.clip(top2[:, 0], -1.0, 1.0)
        d1_full = np.maximum(1.0 - cos1, 0.0)
        d2_full = np.maximum(1.0 - cos2, 1e-6)
        nndr = d1_full / d2_full

        # Size-matched 396 train vs held-out 396 test
        d_tr396 = np.maximum(1.0 - np.max(X_q @ X_train_396.T, axis=1), 0.0)
        d_te396 = np.maximum(1.0 - np.max(X_q @ X_test.T, axis=1), 0.0)
        holdout_closer_pct = float(np.mean(d_tr396 < d_te396) * 100.0)

        return {
            "dcr_tr_med": float(np.median(d1_full)),
            "dcr_tr_p05": float(np.percentile(d1_full, 5)),
            "dcr_tr_min": float(np.min(d1_full)),
            "dcr_tr396_med": float(np.median(d_tr396)),
            "dcr_te396_med": float(np.median(d_te396)),
            "holdout_pct": holdout_closer_pct,
            "nndr_med": float(np.median(nndr)),
            "d_tr396_vec": d_tr396,
            "d_te396_vec": d_te396,
            "nndr_vec": nndr,
        }

    # Evaluate Real baseline on disjoint validation split so both Train_396 and Test_396 are unseen
    real_base = _dcr_nndr_stats(X_val)
    rows = []
    arrays_cache: dict[str, Any] = {"Real Val (Baseline)": real_base}

    y_1000 = rng.choice(y_train, size=1000, replace=True)
    for model_name, model_dict, fn in (
        ("Beta-cVAE", cvae_models, sample_cvae),
        ("cWGAN-GP", wgan_models, sample_cwgan),
    ):
        res_list = []
        for s in SEEDS_5:
            X_syn = fn(model_dict[s], y_1000, seed=s + 6000)
            st = _dcr_nndr_stats(X_syn)
            res_list.append(st)
            if s == SEED:
                arrays_cache[model_name] = st

        row: dict[str, Any] = {"source": model_name, "n_query": 1000}
        for key, out_k in (
            ("dcr_tr_med", "dcr_train_full_median"),
            ("dcr_tr_p05", "dcr_train_full_p05"),
            ("dcr_tr_min", "dcr_train_full_min"),
            ("dcr_tr396_med", "dcr_train396_median"),
            ("dcr_te396_med", "dcr_test396_median"),
            ("holdout_pct", "holdout_train_closer_pct"),
            ("nndr_med", "nndr_median"),
        ):
            vals = np.asarray([r[key] for r in res_list], dtype=float)
            row[f"{out_k}_mean"] = round(float(vals.mean()), 4 if "pct" not in out_k else 2)
            row[f"{out_k}_std"] = round(float(vals.std()), 4 if "pct" not in out_k else 2)
        rows.append(row)

    rows.insert(
        0,
        {
            "source": "Real Val (Baseline)",
            "n_query": len(X_val),
            "dcr_train_full_median_mean": round(real_base["dcr_tr_med"], 4),
            "dcr_train_full_median_std": 0.0,
            "dcr_train_full_p05_mean": round(real_base["dcr_tr_p05"], 4),
            "dcr_train_full_p05_std": 0.0,
            "dcr_train_full_min_mean": round(real_base["dcr_tr_min"], 4),
            "dcr_train_full_min_std": 0.0,
            "dcr_train396_median_mean": round(real_base["dcr_tr396_med"], 4),
            "dcr_train396_median_std": 0.0,
            "dcr_test396_median_mean": round(real_base["dcr_te396_med"], 4),
            "dcr_test396_median_std": 0.0,
            "holdout_train_closer_pct_mean": round(real_base["holdout_pct"], 2),
            "holdout_train_closer_pct_std": 0.0,
            "nndr_median_mean": round(real_base["nndr_med"], 4),
            "nndr_median_std": 0.0,
        },
    )

    # Retrieve top-2 nearest real sentences from deduplicated pool across all 7 topics
    y_topics = np.arange(7, dtype=np.int64)
    retrieved_rows = []
    for model_name, model_obj, fn in (
        ("Beta-cVAE", cvae_models[SEED], sample_cvae),
        ("cWGAN-GP", wgan_models[SEED], sample_cwgan),
    ):
        X_one_per_topic = fn(model_obj, y_topics, seed=SEED + 7000)
        sims_all = X_one_per_topic @ X_pool.T
        for tid in range(7):
            top2_idx = np.argsort(sims_all[tid])[::-1][:2]
            for rank, idx_r in enumerate(top2_idx, start=1):
                rec_row = df_pool.iloc[int(idx_r)]
                orig_idx = int(unique_idx[int(idx_r)])
                clean_split = "val" if orig_idx in set(splits["val_idx"].tolist()) else rec_row["split"]
                retrieved_rows.append(
                    {
                        "generator": model_name,
                        "conditioned_topic": topic_names[tid],
                        "match_rank": rank,
                        "cosine_sim": round(float(sims_all[tid, idx_r]), 4),
                        "retrieved_split": clean_split,
                        "retrieved_lang": rec_row["lang_code"],
                        "retrieved_topic": rec_row["topic"],
                        "topic_match": bool(rec_row["topic"] == topic_names[tid]),
                        "retrieved_text": str(rec_row["text"])[:130],
                    }
                )

    return pd.DataFrame(rows), arrays_cache, pd.DataFrame(retrieved_rows)


def run_latent_analysis_and_interpolation(
    df: pd.DataFrame,
    splits: dict[str, Any],
    cvae_seed42: BetaCVAE,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze 16D latent space and interpolate smoothly across topic & across language."""
    X_raw, y_all = splits["X"], splits["y_topic"]
    unique_idx = splits["unique_idx"]
    X_pool = X_raw[unique_idx]
    df_pool = df.iloc[unique_idx].reset_index(drop=True)

    Z_mu, _ = encode_cvae(cvae_seed42, X_raw, y_all)

    pca_z = PCA(n_components=2, random_state=SEED).fit(Z_mu[unique_idx])
    Z_2d = pca_z.transform(Z_mu)
    evr_2d = float(np.sum(pca_z.explained_variance_ratio_))

    test_df = df.iloc[splits["test_idx"]]

    def _pick_extreme_anchor(lang_code: str, topic: str, pick_max_pc1: bool, exclude_pg: str | None = None) -> int:
        sub = test_df[(test_df["lang_code"] == lang_code) & (test_df["topic"] == topic)]
        if exclude_pg is not None:
            sub = sub[sub["parallel_group"] != exclude_pg]
        if len(sub) == 0:
            raise ValueError(f"Missing anchor for {lang_code}/{topic} in test split.")
        scores = Z_2d[sub.index.to_numpy(), 0]
        pos = int(np.argmax(scores) if pick_max_pc1 else np.argmin(scores))
        return int(sub.index[pos])

    # Pick Kazakh island health anchor (min PC1) & non-parallel English anchors (max PC1)
    idx_kk_health = _pick_extreme_anchor("kk", "health", pick_max_pc1=False)
    kk_pg = str(df.loc[idx_kk_health, "parallel_group"])
    idx_en_health = _pick_extreme_anchor("en", "health", pick_max_pc1=True, exclude_pg=kk_pg)
    idx_en_sports = _pick_extreme_anchor("en", "sports", pick_max_pc1=True, exclude_pg=kk_pg)

    paths = [
        ("Cross-Topic (en/health -> en/sports)", idx_en_health, idx_en_sports),
        ("Cross-Language (kk/health -> en/health)", idx_kk_health, idx_en_health),
    ]

    alphas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    interp_rows = []
    traj_2d: dict[str, np.ndarray] = {}

    cvae_seed42.eval()
    for path_name, idx_a, idx_b in paths:
        za, zb = torch.from_numpy(Z_mu[idx_a]), torch.from_numpy(Z_mu[idx_b])
        ca = _one_hot(np.array([y_all[idx_a]]), 7)[0]
        cb = _one_hot(np.array([y_all[idx_b]]), 7)[0]
        emb_a, emb_b = X_raw[idx_a], X_raw[idx_b]

        pts_mu = []
        for alpha in alphas:
            z_al = ((1.0 - alpha) * za + alpha * zb).unsqueeze(0)
            c_al = ((1.0 - alpha) * ca + alpha * cb).unsqueeze(0)
            with torch.no_grad():
                x_dec = cvae_seed42.decode(z_al, c_al).numpy()[0]
            pts_mu.append(z_al.numpy()[0])

            cos_a = float(np.dot(x_dec, emb_a))
            cos_b = float(np.dot(x_dec, emb_b))
            sims = X_pool @ x_dec
            nn_idx = int(np.argmax(sims))
            rec = df_pool.iloc[nn_idx]

            interp_rows.append(
                {
                    "path": path_name,
                    "alpha": alpha,
                    "cos_to_start": round(cos_a, 4),
                    "cos_to_end": round(cos_b, 4),
                    "nn_cosine": round(float(sims[nn_idx]), 4),
                    "nn_lang": rec["lang_code"],
                    "nn_topic": rec["topic"],
                    "nn_text": str(rec["text"])[:115],
                }
            )
        traj_2d[path_name] = pca_z.transform(np.asarray(pts_mu))

    viz_cache = {"Z_2d": Z_2d[unique_idx], "df_viz": df_pool, "evr_2d": evr_2d, "traj_2d": traj_2d}
    return pd.DataFrame(interp_rows), viz_cache


# ---------------------------------------------------------------------------
# Publication-Quality Okabe-Ito Plots (Zero Legend Overlap)
# ---------------------------------------------------------------------------


def plot_beta_sweep(beta_df: pd.DataFrame, best_beta: float, close: bool = True) -> plt.Figure:
    """Plot 1x3 Rate-Distortion, KL/Active Units, and Validation FED vs TSTR curve."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.7))
    bx = beta_df["beta"].to_numpy()

    axes[0].errorbar(
        bx, beta_df["val_recon_cos_mean"], yerr=beta_df["val_recon_cos_std"],
        marker="o", linewidth=2.1, color=PALETTE["blue"], capsize=3, label="Val Recon Cosine",
    )
    axes[0].plot(bx, beta_df["test_recon_cos_mean"], marker="s", linestyle="--", color=PALETTE["teal"], label="Test Recon Cosine")
    axes[0].axvline(best_beta, color=PALETTE["vermilion"], linestyle=":", linewidth=1.6, label=f"Selected beta={best_beta}")
    axes[0].set_xscale("log")
    axes[0].set_title("A. Reconstruction Cosine vs. Beta")
    axes[0].set_xlabel("KL Weight (beta, log scale)")
    axes[0].set_ylabel("Mean Cosine(x, x_hat)")
    axes[0].legend(loc="lower left", fontsize=8.2)

    ax_kl = axes[1]
    l1 = ax_kl.errorbar(
        bx, beta_df["val_kl_mean"], yerr=beta_df["val_kl_std"],
        marker="o", linewidth=2.1, color=PALETTE["vermilion"], capsize=3, label="Val KL Divergence",
    )
    ax_kl.axvline(best_beta, color=PALETTE["slate"], linestyle=":", linewidth=1.4)
    ax_kl.set_xscale("log")
    ax_kl.set_xlabel("KL Weight (beta, log scale)")
    ax_kl.set_ylabel("KL Divergence (nats)", color=PALETTE["vermilion"])
    ax_act = ax_kl.twinx()
    ax_act.spines["top"].set_visible(False)
    l2 = ax_act.errorbar(
        bx, beta_df["active_units_mean"], yerr=beta_df["active_units_std"],
        marker="^", linestyle="--", linewidth=1.9, color=PALETTE["green"], capsize=3, label="Active Units (Var>0.01)",
    )
    ax_act.set_ylabel("Active Latent Units (out of 16)", color=PALETTE["green"])
    ax_act.set_ylim(-0.5, 17.5)
    ax_kl.set_title("B. Posterior Collapse at High Beta")
    ax_kl.legend(handles=[l1, l2], labels=["Val KL Divergence", "Active Units (Var>0.01)"], loc="upper right", fontsize=8.0)

    ax_fed = axes[2]
    f1 = ax_fed.errorbar(
        bx, beta_df["val_fed_mean"], yerr=beta_df["val_fed_std"],
        marker="o", linewidth=2.1, color=PALETTE["navy"], capsize=3, label="Val FED (lower better)",
    )
    ax_fed.axvline(best_beta, color=PALETTE["vermilion"], linestyle=":", linewidth=1.5)
    ax_fed.set_xscale("log")
    ax_fed.set_xlabel("KL Weight (beta, log scale)")
    ax_fed.set_ylabel("Frechet Embedding Distance", color=PALETTE["navy"])
    ax_tstr = ax_fed.twinx()
    ax_tstr.spines["top"].set_visible(False)
    f2 = ax_tstr.errorbar(
        bx, beta_df["val_tstr_f1_mean"], yerr=beta_df["val_tstr_f1_std"],
        marker="D", linestyle="--", linewidth=1.9, color=PALETTE["orange"], capsize=3, label="Val TSTR Macro-F1",
    )
    ax_tstr.set_ylabel("Val TSTR Macro-F1", color=PALETTE["orange"])
    ax_fed.set_title("C. Generative Quality vs. Downstream Utility")
    ax_fed.legend(handles=[f1, f2], labels=["Val FED (lower better)", "Val TSTR Macro-F1"], loc="center left", fontsize=8.0)

    fig.suptitle("Figure 1. Beta-cVAE Regularization Sweep Across 5 Seeds (Mean +/- SD)", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage2_beta_sweep.png", close=close)
    return fig


def plot_latent_and_interpolation(
    df: pd.DataFrame,
    viz_cache: dict[str, Any],
    interp_df: pd.DataFrame,
    close: bool = True,
) -> plt.Figure:
    """Plot 1x3 VAE 2D latent space by language, by topic + interpolation trajectories & cosines."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    df_v = viz_cache.get("df_viz", df)
    Z_2d = viz_cache["Z_2d"]
    evr_pct = viz_cache["evr_2d"] * 100.0
    topics = sorted(df_v["topic"].unique())
    topic_palette = {t: OKABE_CYCLE[i % len(OKABE_CYCLE)] for i, t in enumerate(topics)}

    for lg in LANG_ORDER:
        m = (df_v["lang_code"] == lg).to_numpy()
        axes[0].scatter(Z_2d[m, 0], Z_2d[m, 1], s=8, alpha=0.5, color=LANG_COLORS[lg], label=lg.upper())
    axes[0].set_title(f"A. Beta-cVAE Latent PCA-2D by Language ({evr_pct:.1f}% Var)")
    axes[0].set_xlabel("Latent PC 1")
    axes[0].set_ylabel("Latent PC 2")
    axes[0].legend(markerscale=2.2, loc="upper right", fontsize=8.0)

    for tp in topics:
        m = (df_v["topic"] == tp).to_numpy()
        axes[1].scatter(Z_2d[m, 0], Z_2d[m, 1], s=8, alpha=0.45, color=topic_palette[tp], label=tp)
    for path_name, ls, col in zip(viz_cache["traj_2d"], ("-", "--"), (PALETTE["navy"], PALETTE["vermilion"])):
        pts = viz_cache["traj_2d"][path_name]
        axes[1].plot(pts[:, 0], pts[:, 1], marker="o", markersize=4.5, linewidth=2.0, linestyle=ls, color=col, label=path_name.split(" ")[0])
    axes[1].set_title("B. Latent PCA-2D by Topic & Interpolation Paths")
    axes[1].set_xlabel("Latent PC 1")
    axes[1].set_ylabel("Latent PC 2")
    axes[1].legend(markerscale=1.6, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.2)

    for idx_p, (path_name, sub) in enumerate(interp_df.groupby("path")):
        col_s = PALETTE["blue"] if idx_p == 0 else PALETTE["teal"]
        col_e = PALETTE["orange"] if idx_p == 0 else PALETTE["vermilion"]
        ls = "-" if idx_p == 0 else "--"
        short = path_name.split(" ")[0]
        axes[2].plot(sub["alpha"], sub["cos_to_start"], marker="o", linestyle=ls, linewidth=2.0, color=col_s, label=f"{short}: vs Start")
        axes[2].plot(sub["alpha"], sub["cos_to_end"], marker="s", linestyle=ls, linewidth=2.0, color=col_e, label=f"{short}: vs End")
    axes[2].set_title("C. Smooth Semantic Transition Along Alpha")
    axes[2].set_xlabel("Interpolation Coefficient (alpha)")
    axes[2].set_ylabel("Decoded Cosine to Endpoint Anchor")
    axes[2].set_ylim(-0.2, 1.05)
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6)

    fig.suptitle("Figure 2. Beta-cVAE Latent Geometry and Cross-Topic / Cross-Language Interpolations", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage2_latent_and_interpolation.png", close=close)
    return fig


def plot_gan_diagnostics_and_collapse(
    wgan_hist: pd.DataFrame,
    quality_df: pd.DataFrame,
    lang_cov_df: pd.DataFrame,
    close: bool = True,
) -> plt.Figure:
    """Plot WGAN-GP training curves, Precision/Recall/Collapse bars, and language coverage."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))

    ax_w = axes[0]
    lw = ax_w.plot(wgan_hist["epoch"], wgan_hist["w_distance"], color=PALETTE["blue"], linewidth=1.8, label="Wasserstein Est.")
    ax_w.set_xlabel("Epoch")
    ax_w.set_ylabel("Critic Score Gap (D_real - D_fake)", color=PALETTE["blue"])
    ax_gp = ax_w.twinx()
    ax_gp.spines["top"].set_visible(False)
    lgp = ax_gp.plot(wgan_hist["epoch"], wgan_hist["grad_penalty"], color=PALETTE["vermilion"], linewidth=1.6, linestyle="--", label="Gradient Penalty")
    ax_gp.set_ylabel("Gradient Penalty", color=PALETTE["vermilion"])
    ax_w.set_title("A. cWGAN-GP Training Dynamics (Seed=42)")
    ax_w.legend(lw + lgp, [ln.get_label() for ln in (lw + lgp)], loc="upper right", fontsize=8.0)

    metrics = [("precision", "Precision"), ("recall", "Recall"), ("unique_nn_ratio", "Unique 1-NN"), ("cond_topic_acc", "Topic Acc")]
    x_pos = np.arange(len(metrics))
    w = 0.25
    colors_m = [PALETTE["slate"], PALETTE["blue"], PALETTE["vermilion"]]
    for i, (_, row) in enumerate(quality_df.iterrows()):
        means = [row[f"{m}_mean"] for m, _ in metrics]
        stds = [row[f"{m}_std"] for m, _ in metrics]
        axes[1].bar(x_pos + (i - 1) * w, means, width=w, yerr=stds, capsize=3, color=colors_m[i], label=row["model"])
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([lbl for _, lbl in metrics], fontsize=8.8)
    axes[1].set_ylim(0.0, 1.12)
    axes[1].set_ylabel("Score in [0, 1]")
    axes[1].set_title("B. Quality & Anti-Collapse Check (N=396)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.6)

    models_order = quality_df["model"].tolist()
    xl = np.arange(len(LANG_ORDER))
    for i, mname in enumerate(models_order):
        sub = lang_cov_df[lang_cov_df["model"] == mname].set_index("lang_code").loc[LANG_ORDER]
        axes[2].bar(xl + (i - 1) * w, sub["share_pct_mean"], width=w, yerr=sub["share_pct_std"], capsize=3, color=colors_m[i], label=mname)
    axes[2].axhline(25.0, color=PALETTE["navy"], linestyle=":", linewidth=1.3, label="Uniform 25%")
    axes[2].set_xticks(xl)
    axes[2].set_xticklabels([lg.upper() for lg in LANG_ORDER])
    axes[2].set_ylabel("Predicted Language Share (%)")
    axes[2].set_title("C. Multilingual Mode Coverage (en/ru/kk/de)")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)

    fig.suptitle("Figure 3. cWGAN-GP Dynamics, Fidelity vs. Diversity, and Language Mode Coverage", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage2_gan_diagnostics_and_collapse.png", close=close)
    return fig


def plot_tstr_and_augmentation(
    tstr_df: pd.DataFrame,
    tstr_lang_df: pd.DataFrame,
    close: bool = True,
) -> plt.Figure:
    """Plot 1x2 overall TSTR/TR+S Macro-F1 & Accuracy and per-language Macro-F1 breakdown."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2))

    y = np.arange(len(tstr_df))
    h = 0.36
    axes[0].barh(y - h / 2, tstr_df["macro_f1_mean"], height=h, xerr=tstr_df["macro_f1_std"], capsize=3, color=PALETTE["teal"], label="Macro-F1")
    axes[0].barh(y + h / 2, tstr_df["accuracy_mean"], height=h, xerr=tstr_df["accuracy_std"], capsize=3, color=PALETTE["blue"], label="Accuracy")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(tstr_df["regime"], fontsize=8.6)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_xlabel("Untouched Test Score (Mean +/- SD over 5 Seeds)")
    axes[0].set_title("A. Train-on-Synthetic / Real Augmentation Utility")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)

    regimes = tstr_df["regime"].tolist()
    xl = np.arange(len(LANG_ORDER))
    bw = 0.16
    r_colors = [PALETTE["navy"], PALETTE["blue"], PALETTE["vermilion"], PALETTE["teal"], PALETTE["orange"]]
    for i, reg in enumerate(regimes):
        sub = tstr_lang_df[tstr_lang_df["regime"] == reg].set_index("lang_code").loc[LANG_ORDER]
        axes[1].bar(xl + (i - 2) * bw, sub["macro_f1_mean"], width=bw, yerr=sub["macro_f1_std"], capsize=2, color=r_colors[i], label=reg)
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels([lg.upper() for lg in LANG_ORDER])
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("Macro-F1 per Language")
    axes[1].set_title("B. Per-Language Utility (Synthetic Underperforms on Low-Resource KK)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.6)

    fig.suptitle("Figure 4. Downstream Classification Utility on Untouched Held-Out Test Split (N=396)", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage2_tstr_and_augmentation.png", close=close)
    return fig


def plot_privacy_dcr(
    privacy_df: pd.DataFrame,
    arrays_cache: dict[str, Any],
    close: bool = True,
) -> plt.Figure:
    """Plot size-matched Train_396 vs Test_396 DCR densities and NNDR privacy ratios."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    bins_dcr = np.linspace(0.0, 0.75, 28)
    for name, col_tr, col_te, ls in (
        ("Beta-cVAE", PALETTE["blue"], PALETTE["sky"], "-"),
        ("cWGAN-GP", PALETTE["vermilion"], PALETTE["orange"], "--"),
    ):
        st = arrays_cache[name]
        axes[0].hist(st["d_tr396_vec"], bins=bins_dcr, density=True, histtype="step", linewidth=2.0, linestyle=ls, color=col_tr, label=f"{name} -> Train_396")
        axes[0].hist(st["d_te396_vec"], bins=bins_dcr, density=True, histtype="step", linewidth=1.8, linestyle=":", color=col_te, label=f"{name} -> Test_396")
    axes[0].set_title("A. Size-Matched Nearest-Neighbor Cosine Distance (DCR)")
    axes[0].set_xlabel("Cosine Distance to Closest Record (1 - max_cos)")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper left", fontsize=8.0)

    nndr_data = [arrays_cache[src]["nndr_vec"] for src in ("Real Val (Baseline)", "Beta-cVAE", "cWGAN-GP")]
    bp = axes[1].boxplot(
        nndr_data,
        tick_labels=["Real Val\n(Baseline)", "Beta-cVAE", "cWGAN-GP"],
        patch_artist=True,
        medianprops={"color": PALETTE["navy"], "linewidth": 2.0},
    )
    for patch, col in zip(bp["boxes"], [PALETTE["slate"], PALETTE["blue"], PALETTE["vermilion"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[1].set_title("B. Nearest-Neighbor Distance Ratio (d1 / d2 vs Full Train)")
    axes[1].set_ylabel("NNDR (Higher Near 1.0 = Less Memorization)")
    axes[1].set_ylim(0.5, 1.03)

    _ = privacy_df
    fig.suptitle("Figure 5. Nearest-Neighbour Memorization & Privacy Audit (Seed=42 Distributions)", fontsize=13.0, fontweight="bold", y=1.03)
    plt.tight_layout()
    save_fig(fig, "stage2_privacy_dcr.png", close=close)
    return fig


def render_stage2_figures(
    df: pd.DataFrame,
    beta_df: pd.DataFrame,
    best_beta: float,
    latent_viz: dict[str, Any],
    interp_df: pd.DataFrame,
    wgan_hist: pd.DataFrame,
    quality_df: pd.DataFrame,
    lang_cov_df: pd.DataFrame,
    tstr_df: pd.DataFrame,
    tstr_lang_df: pd.DataFrame,
    privacy_df: pd.DataFrame,
    privacy_arrays: dict[str, Any],
    close: bool = True,
) -> None:
    """Render and save all 5 Stage 2 figures."""
    plot_beta_sweep(beta_df, best_beta, close=close)
    plot_latent_and_interpolation(df, latent_viz, interp_df, close=close)
    plot_gan_diagnostics_and_collapse(wgan_hist, quality_df, lang_cov_df, close=close)
    plot_tstr_and_augmentation(tstr_df, tstr_lang_df, close=close)
    plot_privacy_dcr(privacy_df, privacy_arrays, close=close)


def run_stage2() -> dict[str, Any]:
    """Execute full Stage 2 pipeline and persist CSV, JSON, PT, and PNG artifacts."""
    t0 = time.perf_counter()
    ensure_dirs()
    set_torch_seed(SEED)

    splits = load_splits()
    df = splits["df"]

    beta_df, best_beta, best_cvae_models = run_beta_sweep(
        splits["X_train"], splits["y_train"],
        splits["X_val"], splits["y_val"],
        splits["X_test"], splits["y_test"],
    )
    beta_df.to_csv(RES_DIR / "stage2_beta_sweep.csv", index=False)

    cvae_models, wgan_models, wgan_hist = train_models_across_seeds(
        splits["X_train"], splits["y_train"], best_beta, precomputed_cvae=best_cvae_models
    )
    wgan_hist.to_csv(RES_DIR / "stage2_wgan_training_history.csv", index=False)

    quality_df, lang_cov_df = evaluate_quality_and_collapse(df, splits, cvae_models, wgan_models)
    quality_df.to_csv(RES_DIR / "stage2_quality_and_collapse.csv", index=False)
    lang_cov_df.to_csv(RES_DIR / "stage2_language_coverage.csv", index=False)

    tstr_df, tstr_lang_df = evaluate_tstr_and_augmentation(df, splits, cvae_models, wgan_models)
    tstr_df.to_csv(RES_DIR / "stage2_tstr_results.csv", index=False)
    tstr_lang_df.to_csv(RES_DIR / "stage2_tstr_per_language.csv", index=False)

    privacy_df, privacy_arrays, retrieved_df = evaluate_privacy_and_retrieval(df, splits, cvae_models, wgan_models)
    privacy_df.to_csv(RES_DIR / "stage2_privacy_audit.csv", index=False)
    retrieved_df.to_csv(RES_DIR / "stage2_retrieved_sentences.csv", index=False)

    interp_df, latent_viz = run_latent_analysis_and_interpolation(df, splits, cvae_models[SEED])
    interp_df.to_csv(RES_DIR / "stage2_interpolations.csv", index=False)

    render_stage2_figures(
        df=df,
        beta_df=beta_df,
        best_beta=best_beta,
        latent_viz=latent_viz,
        interp_df=interp_df,
        wgan_hist=wgan_hist,
        quality_df=quality_df,
        lang_cov_df=lang_cov_df,
        tstr_df=tstr_df,
        tstr_lang_df=tstr_lang_df,
        privacy_df=privacy_df,
        privacy_arrays=privacy_arrays,
        close=True,
    )

    payload = {
        "thesis": THESIS_STATEMENT,
        "split_audit": splits["split_audit"],
        "selected_beta": best_beta,
        "beta_sweep": beta_df.to_dict(orient="records"),
        "quality_and_collapse": quality_df.to_dict(orient="records"),
        "language_coverage": lang_cov_df.to_dict(orient="records"),
        "tstr_overall": tstr_df.to_dict(orient="records"),
        "tstr_per_language": tstr_lang_df.to_dict(orient="records"),
        "privacy_audit": privacy_df.to_dict(orient="records"),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    STAGE2_METRICS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Stage 2 completed cleanly in {payload['elapsed_seconds']}s (best_beta={best_beta}).")
    return payload


if __name__ == "__main__":
    run_stage2()
