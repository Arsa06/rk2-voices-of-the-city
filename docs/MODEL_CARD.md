# Model Card — Voices of the City Multilingual Citizen Router (v1.0)

## 1. Model Details
- **System & Version:** `VoicesRouter v1.0-fair-mitigated` (L2 Logistic Regression on Language-Centered 384D MiniLM Embeddings; baseline comparator `v0.9-raw-baseline`).
- **Owner & Context:** Arsen Kantpay — ML II RK2 Project (*Voices of the City*, Variant 3).
- **Mitigation Config:** Inference-time language probe (`100.00%` accuracy without protected column) + partial/full `train`-fitted language centering (`Centering + Reweigh (w_kk=4.0)`).

## 2. Intended Use & Out-of-Scope Applications
- **Intended Use:** Automated **triage assistance** routing citizen feedback across 7 municipal topics and flagging urgent health/politics queues for human caseworkers across English (`en`), Russian (`ru`), Kazakh (`kk`), and German (`de`).
- **Out-of-Scope:** Autonomous denial of public benefits/medical aid without human review, individual citizen surveillance, or deployment on unmonitored languages/domains.

## 3. Evaluation Data & Leakage Hygiene
- **Corpus:** Public anonymized `mteb/sib200` (FLORES-200 derived). After auditing `396` upstream duplicate `validation == test` rows, splits are strictly disjoint: `train=2,408`, `val=396`, `test=396` (`0` cross-split overlap).

## 4. Fairness & Accuracy Metrics (Untouched Test N=396, 1,000-Bootstrap 95% CIs)
| Metric | Raw Baseline v0.9 | Mitigated Fair v1.0 | Signed Change |
|---|---|---|---|
| Overall Accuracy | `0.7626` `[0.7222, 0.8056]` | **`0.7551`** `[0.7121, 0.7980]` | `-0.0075` |
| Overall Macro-F1 | `0.7551` `[0.7082, 0.7978]` | **`0.7467`** `[0.6983, 0.7886]` | `-0.0084` |
| Kazakh (`kk`) Macro-F1 | `0.6158` `[0.4915, 0.7137]` | **`0.6663`** `[0.5584, 0.7570]` | `+0.0505` |
| Macro-F1 Disparity (`Delta`) | `0.2009` `[0.1037, 0.3632]` | **`0.1388`** `[0.0604, 0.2800]` | `-0.0621` |
| Macro-Recall Disparity (`Delta`) | `0.2407` `[0.1307, 0.3809]` | **`0.1299`** `[0.0494, 0.2765]` | `-0.1108` |
| Urgent Queue `Delta DP` | `0.0707` `[0.0303, 0.2121]` | `0.0202` `[0.0303, 0.1717]` | `-0.0505` |
| Urgent Queue `Delta EOdds` | `0.2800` `[0.1348, 0.5556]` | `0.0800` `[0.0623, 0.3750]` | `-0.2000` |

## 5. Intersectional & Proxy Risks, Harms & Sign-Off Conditions
- **Intersectional Disparity:** Short Kazakh queries (`<=17w`) represent the hardest subgroup due to Kazakh morphological agglutination under subword tokenization.
- **Proxy Leakage:** Dropping `lang_code` does not anonymize language: `non_ascii_ratio` separates Cyrillic vs. Latin (`100%`), `384D` embeddings isolate Kazakh (`~95%`), and character n-grams recover all 4 languages (`100.0%`).
- **Conditional Sign-Off:** Approved ONLY as a **human-in-the-loop triage assistant** with continuous PSI/KS monitoring for Kazakh spikes, urgent-queue SLA audits by language, and documented `v0` rollback.
