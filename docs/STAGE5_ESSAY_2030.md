# My Project in 2030: *Voices of the City* Across Foundation Models, Regulation, Edge AI, and Explainability

**Course:** Machine Learning II (RK2 Capstone — Stage 5)  
**Author:** Arsen Kantpay (Variant 3)  
**Project Thesis:** *"In multilingual text, clusters capture language before meaning."*

---

## Introduction
In 2026, *Voices of the City* demonstrates a structural weakness of current multilingual civic pipelines: off-the-shelf 384-dimensional sentence encoders organize citizen messages by script and language identity (`NMI_lang = 0.2837` vs. `NMI_topic = 0.0036` at $k=2$; Kazakh `99.0%` isolation at $k=7$) before grouping them by civic urgency (`health`, `politics`, infrastructure). By 2030, municipal hotlines will rarely deploy small static bi-encoders trained only on translated parallel news corpora. Yet moving toward larger AI stacks will not automatically erase cross-lingual disparity—instead, four converging forces will reshape how this system must be built and governed.

## 1. Foundation Models
By 2030, static 384D `MiniLM` encoders will be superseded by compact, instruction-tuned multilingual foundation backbones with native Turkic and Cyrillic-Latin morphological tokenization. Unlike 2026 subword tokenizers—where Kazakh's agglutinative suffixes fragment rare words and depress short-message triage (`Macro-F1 = 0.5458` raw on `<=17` words)—2030 byte/morph-aware foundation encoders should yield much stronger zero-shot topic alignment without collapsing Kazakh into an isolated manifold island.

However, **bigger will still not mean neutral**. Foundation models pre-trained primarily on English and Russian web corpora inherit uneven domain priors, verbosity biases, and calibration drift under local Almaty/Astana code-switching (Kazakh-Russian-English mixes). Therefore, *Voices of the City* in 2030 will use a **hybrid architecture**: a frozen multilingual foundation representation feeding a lightweight calibrated linear/retrieval router audited by language centering and subgroup reweighing—not unconstrained generative classification that hallucinates priority flags under adversarial Drift B events.

## 2. Regulation
Municipal complaint routing directly governs access to healthcare, public safety, and civic representation—placing it squarely inside **high-risk public-service AI** categories under mature frameworks such as the **European Union AI Act (Regulation (EU) 2024/1689)** (full enforcement reaching high-risk obligations across 2026–2027 and global regulatory convergence by 2030) as well as Kazakhstan's emerging national AI and personal-data protection laws.

In practice, compliance by 2030 transforms our current static artifacts into mandatory operational infrastructure:
- **Mandatory Living Model Cards & CI Fairness Gates:** Static PDFs like `docs/MODEL_CARD.pdf` evolve into cryptographically signed release manifests where CI blocks deployment if `Urgent ΔEOdds` or minority-language `Urgent TPR` falls below statutory thresholds.
- **Compulsory Human-in-the-Loop & Incident Logging:** Automated routing never closes or denies a citizen request autonomously; every low-confidence or anomalous prediction (`PSI >= 0.25` / dropped softmax margin) logs an immutable audit trail and escalates to a human officer.
- **Data Residency & Consent Boundaries:** Citizen hotline audio and text contain PII and sensitive health/political opinions, requiring strict on-jurisdiction processing rather than third-party API forwarding.

## 3. Edge AI
Cloud-only inference is fragile during municipal emergencies (power/telecom outages, mass flooding, heating failures—exactly when urgent `health` and `politics` traffic spikes alongside severe demographic or concept drift). Following the design philosophy of our 2026 `1.001 MiB` dependency-free `.joblib` container, the 2030 deployment pipeline will **distill** massive teacher foundation models into **INT4/INT8 quantized multilingual student encoders + calibrated linear routing heads** running directly on municipal Edge nodes (regional call-center servers and e-governance kiosks).

Edge deployment delivers three measurable guarantees:
1. **Predictable Sub-20 ms Latency (`p50 = 13.44 ms` baseline):** Instant triage priority queuing without round-trip network jitter.
2. **Privacy by Architecture:** Sensitive citizen messages remain on local municipal hardware; only **anonymized aggregate drift statistics** (binned PSI counts, KS distance scalars, language-mix shares) leave the node for central MLOps monitoring.
3. **Resilient Fallback & Instant Rollback:** Local nodes retain multiple signed router versions (`vN` alongside verified `vN-1`), preserving sub-15-second rollback even when WAN links to central registries fail.

## 4. Explainability
In 2030, accuracy metrics and macro-averaged F1 scores will no longer satisfy city auditors or citizens demanding to know *why* a Kazakh message was routed to standard backlog while an English translation reached the urgent desk. Explainability for *Voices of the City* will combine three concrete mechanisms:
- **Faithful Multilingual Span Attribution:** Token/phrase-level attribution highlighting the exact complaints (`"аурухана"`, `"жедел жәрдем"`, `"wait times"`) that triggered `urgent` routing—stored for caseworker inspection alongside every ticket.
- **Counterfactual Language-Invariance Testing:** Before any model promotion, automated translation-pair counterfactual audits test parallel citizen complaints across `en`/`ru`/`kk`/`de`, rejecting checkpoints whose urgent probability divergence $|P(\text{urgent}\mid x_{\text{kk}}) - P(\text{urgent}\mid x_{\text{en}})|$ exceeds policy bounds.
- **Conformal Abstention & Citizen Appeal Receipts:** Rather than emitting overconfident softmax scores during Concept Drift (`0.6022` mean confidence in *Drift B*), distribution-free **conformal prediction sets** route ambiguous tickets (`{health, travel}` or empty set) directly to bilingual operators and issue citizens transparent queue receipts with a clear right to human appeal.

---

### References
- Adelani, D. I., et al. (2024). *SIB-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in 200+ Languages and Dialects.* EACL 2024.
- Reimers, N., & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation.* EMNLP 2020 (`paraphrase-multilingual-MiniLM-L12-v2`).
- Higgins, I., et al. (2017). *beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.* ICLR 2017.
- Gulrajani, I., et al. (2017). *Improved Training of Wasserstein GANs.* NeurIPS 2017 (`WGAN-GP`).
- Mitchell, M., et al. (2019). *Model Cards for Model Reporting.* FAT* 2019.
- Wolf, M. J., Miller, K., & Grodzinsky, F. S. (2017). *Why We Should Have Seen That Coming: Comments on Microsoft's Tay "Experiment," and Wider Implications.* ACM SIGCAS.
- European Parliament & Council (2024). *Artificial Intelligence Act — Regulation (EU) 2024/1689.* Official Journal of the European Union.
