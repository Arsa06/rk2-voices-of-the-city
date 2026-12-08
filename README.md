# Voices of the City — Multilingual Citizen Feedback Analysis

**Course:** Machine Learning II (RK2 Final Research Project)  
**Author:** Arsen Kantpay (Variant 3)  
**Defended Thesis:** *"In multilingual text, clusters capture language before meaning."*

---

## Scenario & Dataset
A municipal citizen hotline receives messages across multiple languages and scripts (**English**, **Russian**, **Kazakh**, **German**) spanning **7 public topics** (`entertainment`, `geography`, `health`, `politics`, `science/technology`, `sports`, `travel`).

- **Public Corpus:** `mteb/sib200` (derived from FLORES-200, CC-BY-SA-4.0), anonymized & non-PII.
- **Scale:** `3,596` short documents (`899` per language across `train=701`, `validation=99`, `test=99` disjoint sentence groups).
- **Representation:** 384-dimensional L2-normalized sentence embeddings extracted with `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

## Project Roadmap
- **Stage 1 (Week 1):** Unsupervised clustering, PCA vs. UMAP comparison, 20-bootstrap ARI stability, language-centering ablation, and null-model trap experiment.
- **Stage 2 (Week 2):** Variational Autoencoder (VAE + beta sweep) & Generative Adversarial Network (WGAN-GP) on embeddings, mode-collapse tests, TSTR, nearest-neighbor privacy check.
- **Stage 3 (Week 2):** Multilingual fairness evaluation (with 95% bootstrap CIs), intersectional & proxy bias audit, mitigation trade-off curve, and 1-page Model Card.
- **Stage 4 (Week 3):** FastAPI routing API (`/predict`, `/health`), Docker container, `pytest` suite, GitHub Actions CI, drift monitoring (PSI + KS), and rollback plan.
- **Stage 5 (Week 3):** Case study (*Microsoft Tay*) and *My Project in 2030* essay.

## Quickstart (Reproducing Stage 0 Data Prep)
```bash
pip install -r requirements.txt
python -m src.data_prep
```
