# Voices of the City — Multilingual Citizen Feedback Analysis

**Course:** Machine Learning II (RK2 Final Research Project)  
**Author:** Arsen Kantpay (Variant 3)  
**Defended Thesis:** *"In multilingual text, clusters capture language before meaning."*

---

## Scenario & Dataset
A municipal citizen hotline receives messages across multiple languages and scripts (**English**, **Russian**, **Kazakh**, **German**) spanning **7 public topics** (`entertainment`, `geography`, `health`, `politics`, `science/technology`, `sports`, `travel`).

- **Public Corpus:** `mteb/sib200` (derived from FLORES-200, CC-BY-SA-4.0), anonymized & non-PII.
- **Scale:** `3,596` short documents (`899` per language across `train=701`, `validation=99`, `test=99` disjoint parallel groups).
- **Representation:** 384-dimensional L2-normalized sentence embeddings extracted with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## Project Roadmap
- **Stage 1 (Week 1 — Completed):** Unsupervised clustering, PCA vs. UMAP comparison, 20-bootstrap ARI stability, language-centering ablation, and null-model trap experiment ([`notebooks/01_stage1_unsupervised.ipynb`](notebooks/01_stage1_unsupervised.ipynb)).
- **Stage 2 (Week 2 — Upcoming):** Variational Autoencoder (VAE + beta sweep) & Generative Adversarial Network (WGAN-GP) on embeddings, mode-collapse tests, TSTR, nearest-neighbor privacy check.
- **Stage 3 (Week 2 — Upcoming):** Multilingual fairness evaluation (with 95% bootstrap CIs), intersectional & proxy bias audit, mitigation trade-off curve, and 1-page Model Card.
- **Stage 4 (Week 3 — Upcoming):** FastAPI routing API (`/predict`, `/health`), Docker container, `pytest` suite, GitHub Actions CI, drift monitoring (PSI + KS), and rollback plan.
- **Stage 5 (Week 3 — Upcoming):** Case study (*Microsoft Tay*) and *My Project in 2030* essay.

---

## Quickstart (Reproducing Stages 0–1)
```bash
pip install -r requirements.txt
python -m src.data_prep
python -m src.stage1_unsupervised
```
Or run the executed notebook interactively: [`notebooks/01_stage1_unsupervised.ipynb`](notebooks/01_stage1_unsupervised.ipynb).

---

## Stage 1 Key Results (Week 1 Check-In)
All stochastic Stage 1 evaluations report **mean +/- std across 5 random seeds** (`42..46`), stability is measured over **20 bootstrap resamples**, and all artifacts are reproducible from [`src/stage1_unsupervised.py`](src/stage1_unsupervised.py).

1. **Cosine Similarity Geometry & Language Bias:**
   - On raw 384D embeddings, **same-language / different-topic** pairs sit closer in cosine space (`0.1249 +/- 0.2551`) than **different-language / same-topic** non-parallel pairs (`0.1096 +/- 0.1283`).
   - Subtracting per-language centroids (**language centering**) collapses `Same Lang | Diff Topic` cosine to `-0.0035 +/- 0.2233` while slightly sharpening `Diff Lang | Exact Translation` pairs from `0.6392` to `0.6499`.
2. **Evidence FOR & AGAINST the Thesis (Low $k$, Kazakh Isolation & High $k$):**
   - At coarse granularity ($k=2$), clusters capture **language before meaning** almost exclusively: `Raw UMAP-15` achieves `NMI_lang = 0.2837 +/- 0.0069` vs. `NMI_topic = 0.0036 +/- 0.0004` (`PCA-15`: `0.3102` vs. `0.0023`).
   - At $k=7$ on raw embeddings, high-resource `en`/`ru`/`de` align substantially by topic, yet under-represented Kazakh (`kk`) collapses into a nearly pure **99.0% language island** (`size=575`, Cluster 0 in [`results/stage1_cluster_profiles.csv`](results/stage1_cluster_profiles.csv)) spanning mixed topics.
   - Applying **language centering** at $k=7$ raises `UMAP-15 + KMeans` topic alignment from `NMI_topic = 0.3655 +/- 0.0088` (`ARI = 0.2588`) to **`0.4258 +/- 0.0105`** (`ARI = 0.3489`) and cuts `NMI_lang` from `0.1643` to `0.1246`, although higher-order covariance differences leave a residual `kk (100.0%)` cluster (`size=445`).
3. **Method Selection, 20-Bootstrap Stability & DBSCAN Failure:**
   - 20-bootstrap Adjusted Rand Index (`k=7`): `PCA-15 + KMeans` **`0.7542 +/- 0.1096`**, `UMAP-15 + KMeans` **`0.6718 +/- 0.0536`**, `UMAP-15 + Agglomerative` **`0.6174 +/- 0.0452`**, `PCA-15 + Agglomerative` `0.4849 +/- 0.0597`.
   - Cosine `DBSCAN` breaks on 384D unit-sphere embeddings due to distance concentration: tight `eps=0.20..0.30` marks `80.3%–85.0%` (`Raw-384D`) or `85.2%–89.3%` (`Lang-Centered-384D`) of messages as `-1` noise, whereas `eps=0.60` merges 97%–98% of points into `1` giant cluster.
4. **Null-Model Trap (`k=7`):**
   - UMAP-2D produces visually tight Voronoi clusters and high Euclidean Silhouette scores even on structureless data: **Real Embeddings `0.4470 +/- 0.0039`**, **Feature-Permuted Null `0.3525 +/- 0.0012`**, and **Spherical Gaussian Noise `0.3530 +/- 0.0024`**.
   - In contrast, native cosine `PCA-15` Silhouette drops cleanly from **`0.3070 +/- 0.0030`** (Real) to **`0.0950 +/- 0.0010`** (Permuted) and **`0.0826 +/- 0.0009`** (Gaussian), with 80%-subsample ARI falling from `0.7881` to `0.1179` on Gaussian noise.

### Generated Stage 1 Artifacts
- Figures: [`figures/stage1_eda_cosine.png`](figures/stage1_eda_cosine.png), [`figures/stage1_pca_vs_umap.png`](figures/stage1_pca_vs_umap.png), [`figures/stage1_k_selection.png`](figures/stage1_k_selection.png), [`figures/stage1_stability_and_centering.png`](figures/stage1_stability_and_centering.png), [`figures/stage1_null_model_trap.png`](figures/stage1_null_model_trap.png)
- Metrics & Tables: [`results/stage1_metrics.json`](results/stage1_metrics.json), [`results/stage1_cosine_structure.csv`](results/stage1_cosine_structure.csv), [`results/stage1_k_sweep.csv`](results/stage1_k_sweep.csv), [`results/stage1_methods_comparison.csv`](results/stage1_methods_comparison.csv), [`results/stage1_dbscan_sweep.csv`](results/stage1_dbscan_sweep.csv), [`results/stage1_bootstrap_stability.csv`](results/stage1_bootstrap_stability.csv), [`results/stage1_cluster_profiles.csv`](results/stage1_cluster_profiles.csv), [`results/stage1_null_trap.csv`](results/stage1_null_trap.csv)

---

## AI Tools Disclosure
Following course policy (§5), generative AI coding assistance was used for code structuring, visualization boilerplate, and documentation drafting. Every experiment, statistical check, and claim reported above was independently executed, audited, and verified against reproducible repository scripts.
