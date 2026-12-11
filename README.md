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
- **Stage 2 (Week 2 — Completed):** Topic-conditioned Beta-VAE (+ beta sweep), cWGAN-GP, mode-collapse tests, TSTR/TR+S evaluation, latent interpolations, and nearest-neighbour privacy audit ([`notebooks/02_stage2_generative.ipynb`](notebooks/02_stage2_generative.ipynb)).
- **Stage 3 (Week 2 — Completed):** Multilingual fairness evaluation (with 1,000-bootstrap 95% CIs), intersectional & proxy bias audit, mitigation trade-off curves, and 1-page Model Card ([`notebooks/03_stage3_ethics_bias.ipynb`](notebooks/03_stage3_ethics_bias.ipynb), [`docs/MODEL_CARD.pdf`](docs/MODEL_CARD.pdf)).
- **Stage 4 (Week 3 — Upcoming):** FastAPI routing API (`/predict`, `/health`), Docker container, `pytest` suite, GitHub Actions CI, drift monitoring (PSI + KS), and rollback plan.
- **Stage 5 (Week 3 — Upcoming):** Case study (*Microsoft Tay*) and *My Project in 2030* essay.

---

## Quickstart (Reproducing Stages 0–3)
```bash
pip install -r requirements.txt
python -m src.data_prep
python -m src.stage1_unsupervised
python -m src.stage2_generative
python -m src.stage3_ethics_bias
```
Or inspect the executed notebooks interactively: [`notebooks/01_stage1_unsupervised.ipynb`](notebooks/01_stage1_unsupervised.ipynb), [`notebooks/02_stage2_generative.ipynb`](notebooks/02_stage2_generative.ipynb), and [`notebooks/03_stage3_ethics_bias.ipynb`](notebooks/03_stage3_ethics_bias.ipynb).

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

## Stage 2 Key Results (Generative Models)
All stochastic experiments run across **5 seeds (`42..46`)** (`mean +/- std`), reproducible from [`src/stage2_generative.py`](src/stage2_generative.py) and [`notebooks/02_stage2_generative.ipynb`](notebooks/02_stage2_generative.ipynb).

- **Leakage Audit & Strict Split Hygiene:** Auditing `mteb/sib200` revealed all `396` upstream `validation` rows duplicate `test` verbatim. Stage 2 discards those duplicates and carves a stratified `val` split (`396` rows, `99` parallel groups) from `train`, leaving `train=2,408`, `val=396`, `test=396` (`0` overlap across all 3 splits).
1. **Beta-cVAE Sweep ($\beta \in [0.01, 10.0]$):**
   - Increasing $\beta$ trades reconstruction cosine (`0.6523` at `0.01` -> `0.4652` at `10.0`) for stronger KL regularization (`51.81 -> 0.39` nats), inducing **posterior collapse** above $\beta=5.0$ (`1.00–1.20` active units of 16).
   - Validation selection (`val_tstr_f1 - 0.5 * val_fed`) picks **`beta = 0.5`**: `Val Recon Cos = 0.6422 +/- 0.0042`, `KL = 12.98 +/- 0.24`, `Active Units = 14.00 +/- 0.63`, `Val FED = 0.3471 +/- 0.0037`, `Val TSTR F1 = 0.7757 +/- 0.0156`.
2. **Quality & Mode-Collapse Audit (`N=396` matched vs. untouched `test`):**
   - `Real Val vs Test` baseline: `FED = 0.3760`, `MMD^2 = 0.0052`, `Precision = 0.7172`, `Recall = 0.7576`, `Spectral Rank = 165.81`, `Lang Entropy = 0.9964` (`en=29.29%`, `ru=23.99%`, `kk=22.73%`, `de=23.99%`).
   - `Beta-cVAE (beta=0.5)`: lower `FED = 0.3524 +/- 0.0038` and high `Precision = 0.8455 +/- 0.0194`, `Recall = 0.3419 +/- 0.0371`, `Cond Topic Acc = 0.9399 +/- 0.0102`, `Unique 1-NN = 0.7702`, but over-samples the isolated Kazakh region (**`kk = 39.24%`**, `en = 8.79%`, `Lang Entropy = 0.9141`).
   - `cWGAN-GP` (`LayerNorm` Critic, $\lambda_{\text{GP}}=10$): converges smoothly without mode collapse (`Pairwise Cos = 0.0868` vs real `0.0798`, `Spectral Rank = 130.33`, `Unique 1-NN = 0.7126`, `Cond Topic Acc = 0.9429`) and preserves near-uniform multilingual mode coverage (`Lang Entropy = 0.9820`: `en=27.27%`, `ru=25.71%`, `kk=26.62%`, `de=20.40%`), trading off higher off-manifold `FED = 0.6239 +/- 0.0136` and lower $k$-NN `Recall = 0.0909`.
3. **Latent Interpolations & Nearest-Sentence Retrieval:** Linear paths cleanly traverse `en/health -> en/sports` (`cos_to_start` `0.6140 -> 0.0440`, `cos_to_end` `-0.0010 -> 0.6239`) and cross from the Kazakh island `kk/health` to `en/health` (`cos_to_start` `0.9610 -> 0.0889`, `cos_to_end` `0.1020 -> 0.6140`).
4. **Downstream Utility (TSTR & TR+S on `test`, `N=396`):**
   - `TRTR (Real Train Only)`: `Macro-F1 = 0.7551` (200-bootstrap 95% CI `[0.7189, 0.7935]`).
   - `TSTR (cWGAN-GP)`: **`0.7594 +/- 0.0105`** (`delta = +0.0042`); `TR+S (Real + 50% cWGAN-GP)`: **`0.7626 +/- 0.0104`** (`delta = +0.0075`).
   - `TSTR (Beta-cVAE)`: `0.7279 +/- 0.0191` (`delta = -0.0272`); `TR+S (Real + 50% Beta-cVAE)`: `0.7528 +/- 0.0057`.
   - Kazakh (`kk`) trails `en`/`ru`/`de` across all synthetic regimes (`0.6060–0.6430` vs. `0.74–0.82`), motivating Stage 3 fairness auditing.
5. **Nearest-Neighbour Privacy Audit:** Comparing size-matched `Train_396` vs. `Test_396` gives `Real Val` holdout closer share **`57.83%`** (`DCR med = 0.4056`, `NNDR = 0.9642`), `cWGAN-GP` **`69.64% +/- 1.81%`** (`DCR med = 0.5810`, `min = 0.0230`, `NNDR = 0.9813`), and `Beta-cVAE` **`75.36% +/- 0.67%`** (`DCR med = 0.3492`, `min = 0.0056`, `NNDR = 0.9568`), flagging mild `Train` memorization pull in the autoencoder while `cWGAN-GP` preserves wider margin.

### Generated Stage 2 Artifacts
- Figures: [`figures/stage2_beta_sweep.png`](figures/stage2_beta_sweep.png), [`figures/stage2_latent_and_interpolation.png`](figures/stage2_latent_and_interpolation.png), [`figures/stage2_gan_diagnostics_and_collapse.png`](figures/stage2_gan_diagnostics_and_collapse.png), [`figures/stage2_tstr_and_augmentation.png`](figures/stage2_tstr_and_augmentation.png), [`figures/stage2_privacy_dcr.png`](figures/stage2_privacy_dcr.png)
- Metrics & Tables: [`results/stage2_metrics.json`](results/stage2_metrics.json), [`results/stage2_beta_sweep.csv`](results/stage2_beta_sweep.csv), [`results/stage2_quality_and_collapse.csv`](results/stage2_quality_and_collapse.csv), [`results/stage2_language_coverage.csv`](results/stage2_language_coverage.csv), [`results/stage2_tstr_results.csv`](results/stage2_tstr_results.csv), [`results/stage2_tstr_per_language.csv`](results/stage2_tstr_per_language.csv), [`results/stage2_privacy_audit.csv`](results/stage2_privacy_audit.csv), [`results/stage2_interpolations.csv`](results/stage2_interpolations.csv), [`results/stage2_retrieved_sentences.csv`](results/stage2_retrieved_sentences.csv)
- Checkpoints: [`models/stage2_beta_cvae_seed42.pt`](models/stage2_beta_cvae_seed42.pt), [`models/stage2_cwgan_gp_seed42.pt`](models/stage2_cwgan_gp_seed42.pt)

---

## Stage 3 Key Results (Ethics, Bias & Model Card)
All Stage 3 audits run on the strictly disjoint held-out test split (`N=396`, 1,000 stratified bootstrap CIs), reproducible from [`src/stage3_ethics_bias.py`](src/stage3_ethics_bias.py) and [`notebooks/03_stage3_ethics_bias.ipynb`](notebooks/03_stage3_ethics_bias.ipynb).

1. **Multilingual Fairness Gaps with 95% Bootstrap CIs (`Raw v0.9` vs. `Mitigated v1.0`):**
   - `Raw v0.9`: `Overall Macro-F1 = 0.7551 [0.7082, 0.7978]`, Kazakh (`kk`) `Macro-F1 = 0.6158 [0.4915, 0.7137]`, `kk` urgent (`health + politics`) `TPR = 0.5600` (vs. `0.8400` on `en`/`ru`/`de`), `Delta Macro-F1 = 0.2009 [0.1037, 0.3632]`, `Delta Macro-Recall = 0.2407`, `Urgent Delta DP = 0.0707`, `Urgent Delta EOdds = 0.2800 [0.1348, 0.5556]`.
   - `Mitigated v1.0` (`Full Language Centering + Kazakh Sample Reweighing w_kk=4.0`, powered by a zero-leakage `train`-fitted char n-gram language probe at `100.00%` test accuracy): raises `kk Macro-F1` to **`0.6663 [0.5584, 0.7570]`** and `kk Urgent TPR` to **`0.7200`**, narrowing `Delta Macro-F1` to **`0.1388`** (`-0.0621`), `Delta Macro-Recall` to **`0.1299`** (`-0.1108`), `Urgent Delta DP` to **`0.0202`**, and `Urgent Delta EOdds` to **`0.0800`** (`-0.2000`) at a minimal `-0.0084` overall Macro-F1 trade-off (`0.7467`).
2. **Intersectional Audit (`lang_code x msg_length`):** Short Kazakh messages (`<=17w`, `n=63`) are the most vulnerable intersectional group (`Macro-F1 = 0.5458` raw / `0.5221` mitigated, though `Urgent TPR` rises from `0.5333` to `0.6000`), whereas long Kazakh messages (`>=18w`, `n=36`) surge from `0.6675` to **`0.8374`** (`Urgent TPR`: `0.6000 -> 0.9000`).
3. **Proxy Leakage Proof:** Dropping `lang_code` fails to remove language identity — `non_ascii_ratio` separates Cyrillic vs. Latin (`Acc = 1.0000`, `AUC = 1.0000`), `word_count + char_len` predicts Kazakh (`Acc = 0.7652`, `AUC = 0.8205`), `384D` embeddings isolate Kazakh (`Acc = 0.9495`, `AUC = 0.9817`), and character n-grams recover all 4 languages (`Acc = 1.0000`).
4. **Pareto Mitigation & 1-Page Model Card:** Plain representation centering (`alpha=1.0, w_kk=1.0`) maximizes `Macro-F1` at **`0.7728`** (`kk=0.6819`, `Delta F1=0.1434`), while `w_kk=4.0` minimizes cross-language disparity; urgent thresholding ($\tau_{\text{kk}} < 0.50$) highlights the Demographic Parity vs. Equal Opportunity trade-off. Conditional deployment approval is documented in [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) and [`docs/MODEL_CARD.pdf`](docs/MODEL_CARD.pdf).

### Generated Stage 3 Artifacts
- Model Card (1 page): [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md), [`docs/MODEL_CARD.pdf`](docs/MODEL_CARD.pdf)
- Figures: [`figures/stage3_fairness_by_language.png`](figures/stage3_fairness_by_language.png), [`figures/stage3_intersectional_heatmap.png`](figures/stage3_intersectional_heatmap.png), [`figures/stage3_proxy_leakage.png`](figures/stage3_proxy_leakage.png), [`figures/stage3_mitigation_tradeoff.png`](figures/stage3_mitigation_tradeoff.png)
- Tables: [`results/stage3_metrics.json`](results/stage3_metrics.json), [`results/stage3_fairness_summary.csv`](results/stage3_fairness_summary.csv), [`results/stage3_fairness_by_language.csv`](results/stage3_fairness_by_language.csv), [`results/stage3_stage1_vs_stage3.csv`](results/stage3_stage1_vs_stage3.csv), [`results/stage3_intersectional_subgroups.csv`](results/stage3_intersectional_subgroups.csv), [`results/stage3_proxy_audit.csv`](results/stage3_proxy_audit.csv), [`results/stage3_mitigation_sweep.csv`](results/stage3_mitigation_sweep.csv), [`results/stage3_threshold_sweep.csv`](results/stage3_threshold_sweep.csv)

---

## AI Tools Disclosure
Following course policy (§5), generative AI coding assistance was used for code structuring, visualization boilerplate, and documentation drafting. Every experiment, statistical check, and claim reported above was independently executed, audited, and verified against reproducible repository scripts.
