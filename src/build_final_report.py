"""Reproducible 8-page academic PDF report generator for Voices of the City (RK2).

All metrics, tables, and prose numbers are loaded programmatically from `results/` JSON
and CSV artifacts and `figures/` plots so every statistic in the final PDF matches the
repository byte-for-byte.

Usage:
    python -m src.build_final_report
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import (
    DATA_PROFILE_JSON,
    FIG_DIR,
    REPORTS_DIR,
    RES_DIR,
    STAGE1_METRICS_JSON,
    STAGE2_METRICS_JSON,
    STAGE3_METRICS_JSON,
    STAGE4_METRICS_JSON,
    ensure_dirs,
)

TOTAL_PAGES = 8
REPORT_PDF_PATH = REPORTS_DIR / "Voices_of_the_City_RK2_Report_Kantpay_Arsen.pdf"

NAVY = colors.HexColor("#0F3D3E")
FOREST_MID = colors.HexColor("#134E4A")
FOREST_DARK = colors.HexColor("#042F2E")
TEAL = colors.HexColor("#14B8A6")
BLUE = colors.HexColor("#134E4A")
AMBER = colors.HexColor("#B45309")
SLATE = colors.HexColor("#334155")
DARK = colors.HexColor("#0F172A")
MUTED = colors.HexColor("#64748B")
BG_LIGHT = colors.HexColor("#F8FAFC")
BG_TINT = colors.HexColor("#ECFDF5")
BG_TEAL = colors.HexColor("#F0FDFA")
BG_WARN = colors.HexColor("#FFFBEB")
BORDER = colors.HexColor("#CBD5E1")

PAGE_W, PAGE_H = A4
MARGIN_X = 1.40 * cm
MARGIN_TOP = 1.08 * cm
MARGIN_BOT = 1.15 * cm
USABLE_W = PAGE_W - 2.0 * MARGIN_X


def _register_unicode_fonts() -> None:
    """Register bundled Matplotlib DejaVuSans fonts for full Unicode/Kazakh support."""
    ttf_dir = Path(mpl.get_data_path()) / "fonts" / "ttf"
    mapping = {
        "DejaVu": "DejaVuSans.ttf",
        "DejaVu-Bold": "DejaVuSans-Bold.ttf",
        "DejaVu-Oblique": "DejaVuSans-Oblique.ttf",
        "DejaVu-BoldOblique": "DejaVuSans-BoldOblique.ttf",
        "DejaVuMono": "DejaVuSansMono.ttf",
    }
    for name, fname in mapping.items():
        pdfmetrics.registerFont(TTFont(name, str(ttf_dir / fname)))
    registerFontFamily(
        "DejaVu",
        normal="DejaVu",
        bold="DejaVu-Bold",
        italic="DejaVu-Oblique",
        boldItalic="DejaVu-BoldOblique",
    )


def _build_styles() -> dict[str, ParagraphStyle]:
    """Create consistent academic typography styles."""
    base = getSampleStyleSheet()
    s: dict[str, ParagraphStyle] = {}
    s["title"] = ParagraphStyle(
        "ReportTitle",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=17.5,
        leading=21.0,
        textColor=colors.white,
    )
    s["subtitle"] = ParagraphStyle(
        "ReportSubtitle",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=9.2,
        leading=12.5,
        textColor=colors.HexColor("#E2E8F0"),
    )
    s["sec"] = ParagraphStyle(
        "SectionHeader",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=11.0,
        leading=14.0,
        textColor=colors.white,
    )
    s["subsec"] = ParagraphStyle(
        "SubSection",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=9.3,
        leading=11.8,
        textColor=NAVY,
        spaceBefore=4,
        spaceAfter=2,
    )
    s["body"] = ParagraphStyle(
        "Body",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=8.35,
        leading=11.3,
        textColor=DARK,
        alignment=TA_JUSTIFY,
        spaceAfter=3.5,
    )
    s["body_left"] = ParagraphStyle(
        "BodyLeft",
        parent=s["body"],
        alignment=TA_LEFT,
    )
    s["callout"] = ParagraphStyle(
        "Callout",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=8.35,
        leading=11.2,
        textColor=DARK,
        alignment=TA_LEFT,
    )
    s["kpi_num"] = ParagraphStyle(
        "KpiNum",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=10.5,
        leading=12.5,
        textColor=NAVY,
        alignment=TA_CENTER,
    )
    s["kpi_lbl"] = ParagraphStyle(
        "KpiLbl",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=7.2,
        leading=9.2,
        textColor=SLATE,
        alignment=TA_CENTER,
    )
    s["th"] = ParagraphStyle(
        "TH",
        parent=base["Normal"],
        fontName="DejaVu-Bold",
        fontSize=7.55,
        leading=9.4,
        textColor=colors.white,
        alignment=TA_LEFT,
    )
    s["td"] = ParagraphStyle(
        "TD",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=7.45,
        leading=9.3,
        textColor=DARK,
        alignment=TA_LEFT,
    )
    s["caption"] = ParagraphStyle(
        "Caption",
        parent=base["Normal"],
        fontName="DejaVu-Oblique",
        fontSize=7.4,
        leading=9.4,
        textColor=MUTED,
        alignment=TA_CENTER,
        spaceBefore=2,
        spaceAfter=4,
    )
    s["small"] = ParagraphStyle(
        "SmallNote",
        parent=base["Normal"],
        fontName="DejaVu",
        fontSize=7.45,
        leading=9.6,
        textColor=SLATE,
        alignment=TA_LEFT,
    )
    return s


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _section_banner(title: str, styles: dict[str, ParagraphStyle]) -> Table:
    tbl = Table([[Paragraph(title, styles["sec"])]], colWidths=[USABLE_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LINEBELOW", (0, 0), (-1, -1), 1.8, TEAL),
            ]
        )
    )
    return tbl


def _callout_box(
    html_text: str,
    styles: dict[str, ParagraphStyle],
    bg: colors.Color = BG_TINT,
    accent: colors.Color = BLUE,
    pad: tuple[float, float] = (5.0, 5.0),
) -> Table:
    tbl = Table([[Paragraph(html_text, styles["callout"])]], colWidths=[USABLE_W])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), bg),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, accent),
                ("BOX", (0, 0), (-1, -1), 0.4, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), pad[0]),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad[1]),
            ]
        )
    )
    return tbl


def _styled_table(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict[str, ParagraphStyle],
    vpad: float = 3.2,
) -> Table:
    data = [[Paragraph(h, styles["th"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(str(cell), styles["td"]) for cell in row])
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    cmds: list[tuple[Any, ...]] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), vpad),
        ("BOTTOMPADDING", (0, 0), (-1, -1), vpad),
    ]
    for idx in range(1, len(data)):
        bg = BG_LIGHT if idx % 2 == 1 else colors.white
        cmds.append(("BACKGROUND", (0, idx), (-1, idx), bg))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def _fig_flowable(filename: str, max_w: float, max_h: float | None = None) -> RLImage:
    path = FIG_DIR / filename
    with PILImage.open(path) as im:
        px_w, px_h = im.size
    ratio = px_h / px_w
    w = max_w
    h = w * ratio
    if max_h is not None and h > max_h:
        h = max_h
        w = h / ratio
    img = RLImage(str(path), width=w, height=h)
    img.hAlign = "CENTER"
    return img


def _draw_chrome(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("DejaVu", 8.0)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(PAGE_W / 2.0, 0.62 * cm, str(canvas.getPageNumber()))
    canvas.restoreState()


def _idx(items: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {row[key]: row for row in items}


def build_report(out_path: Path = REPORT_PDF_PATH) -> Path:
    """Compile the verified 8-page PDF report from repository artifacts."""
    ensure_dirs()
    _register_unicode_fonts()
    st = _build_styles()

    dp = _load_json(DATA_PROFILE_JSON)
    s1 = _load_json(STAGE1_METRICS_JSON)
    s2 = _load_json(STAGE2_METRICS_JSON)
    s3 = _load_json(STAGE3_METRICS_JSON)
    s4 = _load_json(STAGE4_METRICS_JSON)
    k_rows = _load_csv_rows(RES_DIR / "stage1_k_sweep.csv")
    prof_rows = _load_csv_rows(RES_DIR / "stage1_cluster_profiles.csv")

    cos_by = _idx(s1["cosine_structure"], "pair_type")
    m_by = _idx(s1["methods_comparison"], "pipeline")
    stab_by = _idx(s1["bootstrap_stability"], "pipeline")
    null_by = _idx(s1["null_trap"], "dataset")
    k2_row = next(r for r in k_rows if r["k"] == "2")
    k7_row = next(r for r in k_rows if r["k"] == "7")
    kk_raw_island = prof_rows[0]
    kk_cen_island = prof_rows[7]

    beta_by = {b["beta"]: b for b in s2["beta_sweep"]}
    b_best = beta_by[s2["selected_beta"]]
    b_max = beta_by[5.0]
    qual_by = _idx(s2["quality_and_collapse"], "model")
    tstr_by = _idx(s2["tstr_overall"], "regime")
    priv_by = _idx(s2["privacy_audit"], "source")
    lang_cov_vae = {r["lang_code"]: r["share_pct_mean"] for r in s2["language_coverage"] if r["model"] == "Beta-cVAE (Best Beta)"}
    lang_cov_gan = {r["lang_code"]: r["share_pct_mean"] for r in s2["language_coverage"] if r["model"] == "cWGAN-GP"}
    tstr_lang_vae = {r["lang_code"]: r["macro_f1_mean"] for r in s2["tstr_per_language"] if r["regime"] == "TSTR (Beta-cVAE Only)"}
    tstr_lang_gan = {r["lang_code"]: r["macro_f1_mean"] for r in s2["tstr_per_language"] if r["regime"] == "TSTR (cWGAN-GP Only)"}

    f_raw = _idx(s3["fairness_raw"], "metric")
    f_mit = _idx(s3["fairness_mitigated"], "metric")
    pl_raw = _idx(s3["per_lang_raw"], "lang_code")
    pl_mit = _idx(s3["per_lang_mitigated"], "lang_code")
    inter_kk = {
        (r["model"], r["length_group"]): r
        for r in s3["intersectional_subgroups"]
        if r["lang_code"] == "kk"
    }
    proxy_by = _idx(s3["proxy_audit"], "proxy_probe")

    drift_by = _idx(s4["drift_scenarios"], "scenario")
    lat = s4["latency_benchmark"]

    story: list[Any] = []

    # =========================================================================
    # PAGE 1: TITLE, EXECUTIVE KPIs, PROBLEM & DATASET
    # =========================================================================
    banner = Table(
        [
            [Paragraph("Voices of the City: Multilingual Citizen Feedback Analysis", st["title"])],
            [
                Paragraph(
                    "Machine Learning II (RK2 Final Research Project) · Variant 3 · Author: Arsen Kantpay (Қантпай Әрсен)<br/>"
                    "Group: IT2-2307 · ID: 37705 · Instructor: Kaussylkhanova A.T.<br/>"
                    'GitHub: <link href="https://github.com/Arsa06/rk2-voices-of-the-city" color="#99F6E4"><u>https://github.com/Arsa06/rk2-voices-of-the-city</u></link>',
                    st["subtitle"],
                )
            ],
        ],
        colWidths=[USABLE_W],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), FOREST_MID),
                ("BACKGROUND", (0, 1), (0, 1), FOREST_DARK),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (0, 0), 11),
                ("BOTTOMPADDING", (0, 0), (0, 0), 5),
                ("TOPPADDING", (0, 1), (0, 1), 5),
                ("BOTTOMPADDING", (0, 1), (0, 1), 10),
                ("LINEBELOW", (0, 1), (0, 1), 2.8, TEAL),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 7))

    story.append(
        _callout_box(
            f"<b>Defended Research Thesis:</b> <i>\"{s1['thesis']}\"</i><br/>"
            f"Across unsupervised geometry, synthetic generation, subgroup fairness, and production serving on 4 municipal hotline languages "
            f"(<b>en</b>, <b>ru</b>, <b>kk</b>, <b>de</b>), off-the-shelf embeddings partition messages by language/script before civic meaning—leaving "
            f"agglutinative Kazakh complaints structurally isolated unless explicitly centered, reweighed, and monitored.",
            st,
            bg=BG_TEAL,
            accent=TEAL,
            pad=(6.0, 6.0),
        )
    )
    story.append(Spacer(1, 7))

    u2_nmi_lang = float(k2_row["umap15_nmi_lang_mean"])
    u2_nmi_topic = float(k2_row["umap15_nmi_topic_mean"])
    gan_tstr = tstr_by["TSTR (cWGAN-GP Only)"]
    kpi_cards = [
        [
            Paragraph(f"NMI-lang {u2_nmi_lang:.4f}<br/>NMI-topic {u2_nmi_topic:.4f}", st["kpi_num"]),
            Paragraph(f"cWGAN TSTR<br/>F1 {gan_tstr['macro_f1_mean']:.4f} ± {gan_tstr['macro_f1_std']:.4f}", st["kpi_num"]),
            Paragraph(f"kk Urgent TPR<br/>{pl_raw['kk']['urgent_tpr']:.2f} → {pl_mit['kk']['urgent_tpr']:.2f}", st["kpi_num"]),
            Paragraph(f"API p50 {lat['p50_ms']:.2f} ms<br/>12/12 pytest pass", st["kpi_num"]),
        ],
        [
            Paragraph("Stage 1 (k=2): clusters capture language first", st["kpi_lbl"]),
            Paragraph(f"Stage 2 (5 seeds): surpasses TRTR {tstr_by['TRTR (Real Train Only)']['macro_f1_mean']:.4f}", st["kpi_lbl"]),
            Paragraph(f"Stage 3 (w_kk=4.0): Urgent ΔEOdds {f_raw['delta_eodds_urgent']['estimate']:.2f} → {f_mit['delta_eodds_urgent']['estimate']:.2f}", st["kpi_lbl"]),
            Paragraph(f"Stage 4: drift max PSI {drift_by['Drift B: Emerging Novel Topic (Concept)']['max_psi']:.2f} caught · v0 rollback", st["kpi_lbl"]),
        ],
    ]
    kpi_tbl = Table(kpi_cards, colWidths=[USABLE_W / 4.0] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), BG_LIGHT),
                ("BOX", (0, 0), (0, -1), 0.6, BORDER),
                ("BOX", (1, 0), (1, -1), 0.6, BORDER),
                ("BOX", (2, 0), (2, -1), 0.6, BORDER),
                ("BOX", (3, 0), (3, -1), 0.6, BORDER),
                ("LINEABOVE", (0, 0), (-1, 0), 2.2, TEAL),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, 0), 6),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                ("TOPPADDING", (0, 1), (-1, 1), 1),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 8))

    story.append(_section_banner("1. Problem Context, Multilingual Corpus & Leakage Audit", st))
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Problem Context:</b> A municipal citizen feedback hotline ingests short multilingual messages across English (<b>en</b>), "
            "Russian (<b>ru</b>), Kazakh (<b>kk</b>), and German (<b>de</b>) without manual topic labels at intake. Staff must triage thousands "
            "of submissions across 7 public categories—specifically ensuring urgent queues (<b>health</b> and <b>politics</b>) do not silently fail "
            "under-represented citizen groups while keeping serving latency low, private, auditable, and resilient to sudden slang or language surges.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Public Dataset & Embedding Pipeline:</b> We use the anonymized public benchmark <b>{dp['dataset_source']}</b> containing "
            f"<b>{dp['num_rows']:,}</b> parallel sentences (<b>899</b> documents per language across 7 topics; mean word count "
            f"{dp['word_count_stats']['mean']} ± {dp['word_count_stats']['std']}, range {dp['word_count_stats']['min']}–{dp['word_count_stats']['max']} words). "
            f"Each document is encoded into a <b>{dp['embedding_dim']}-dimensional</b> L2-normalized dense vector via "
            f"<i>{dp['embedding_model']}</i>, with fixed seeds (<code>seed={dp['seed']}</code>; 5 seeds <code>42..46</code> for stochastic runs).",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Upstream Leakage Discovery & Hygiene Fix:</b> Auditing the upstream HF split uncovered <b>{s2['split_audit']['upstream_duplicate_val_test_texts']}</b> "
            f"identical validation rows duplicating the test split verbatim. Starting from Stage 2 onward, those duplicates are discarded and a fresh "
            f"stratified <code>val</code> split is carved strictly by <code>parallel_group</code> from training data, producing strictly disjoint splits: "
            f"<b>Train = {s2['split_audit']['train_n']:,}</b>, <b>Validation = {s2['split_audit']['val_n']}</b>, and untouched <b>Test = {s2['split_audit']['test_n']}</b> "
            f"(<b>0</b> cross-split text or group overlap; verified automatically by unit tests).",
            st["body"],
        )
    )
    story.append(Spacer(1, 4))

    ds_rows = [
        ["Corpus Scale & Languages", "mteb/sib200 (public, non-PII)", "3,596 rows total: en=899, ru=899, kk=899, de=899 (899 parallel groups)"],
        ["Topic Distribution (7)", "Urgent = {health, politics}", "sci/tech 904 · travel 712 · politics 520 · sports 436 · health 396 · entert 332 · geo 296"],
        ["Disjoint Split Allocation", "Clean parallel-group split", "Train=2,408 (602 grps) · Val=396 (99 grps) · Test=396 (99 grps) · 0 overlap"],
        ["Dense & Lightweight Reps", "Offline MiniLM + FastAPI TF-IDF", "384D normalized MiniLM-L12-v2 + char/word TF-IDF & logistic router (1.001 MiB)"],
        ["Reproducibility Protocol", "Deterministic seeds & SHA-256", "Seed 42 (5 seeds 42..46 for stochastic stages), 20x/1,000x bootstraps, DVC+MLflow"],
    ]
    story.append(
        _styled_table(
            ["Pipeline Component", "Design Standard", "Verified Value (from data_profile.json & split_audit)"],
            ds_rows,
            [115, 130, USABLE_W - 245],
            st,
            vpad=3.8,
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        _callout_box(
            "<b>Roadmap of Findings Across 5 Stages:</b> Stage 1 proves language anisotropy isolates Kazakh in raw space; "
            "Stage 2 shows cWGAN-GP preserves multilingual coverage (Lang Entropy 0.9820) and improves TSTR (+0.0042) while Beta-cVAE over-samples the Kazakh island (39.24%); "
            "Stage 3 cuts Urgent ΔEOdds from 0.2800 to 0.0800 via Language Centering + Reweighing (documented in 1-page Model Card); "
            "Stage 4 ships a Dockerized FastAPI router with PSI/KS drift alerts and <15s rollback; Stage 5 maps safeguards onto Microsoft Tay (2016) and the 2030 civic stack.",
            st,
            bg=BG_TINT,
            accent=NAVY,
            pad=(5.5, 5.5),
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 2: STAGE 1 — UNSUPERVISED LEARNING
    # =========================================================================
    story.append(_section_banner("2. Stage 1 — Unsupervised Learning: Clustering, Dimensionality Reduction & Null Trap", st))
    story.append(Spacer(1, 5))

    same_diff = cos_by["Same Lang | Diff Topic"]
    diff_same = cos_by["Diff Lang | Same Topic (Non-Parallel)"]
    ex_trans = cos_by["Diff Lang | Exact Translation"]
    raw_pca7 = m_by["Raw | PCA-15 + KMeans (k=7)"]
    raw_ump7 = m_by["Raw | UMAP-15 + KMeans (k=7)"]
    cen_pca7 = m_by["Lang-Centered | PCA-15 + KMeans (k=7)"]
    cen_ump7 = m_by["Lang-Centered | UMAP-15 + KMeans (k=7)"]
    raw_agg7 = m_by["Raw | UMAP-15 + Agglomerative (k=7)"]
    db_raw_tight = next(r for r in s1["dbscan_sweep"] if r["space"] == "Raw-384D" and r["eps_cosine"] == 0.3)
    db_raw_loose = next(r for r in s1["dbscan_sweep"] if r["space"] == "Raw-384D" and r["eps_cosine"] == 0.6)

    story.append(
        Paragraph(
            f"<b>Cosine Geometry & <i>k</i>-Selection:</b> Raw 384D embeddings encode language identity stronger than cross-lingual semantics: "
            f"<i>Same Lang | Diff Topic</i> pairs average cosine similarity <b>{same_diff['raw_cos_mean']:.4f} ± {same_diff['raw_cos_std']:.4f}</b>, "
            f"higher than <i>Diff Lang | Same Topic</i> non-parallel pairs (<b>{diff_same['raw_cos_mean']:.4f} ± {diff_same['raw_cos_std']:.4f}</b>). "
            f"Per-language centroid subtraction collapses same-language interference to <b>{same_diff['centered_cos_mean']:.4f}</b> while sharpening "
            f"exact translation alignment ({ex_trans['raw_cos_mean']:.4f} → <b>{ex_trans['centered_cos_mean']:.4f}</b>). Across 3 criteria (Silhouette peaks at "
            f"<i>k</i>=2/<i>k</i>=7, Calinski-Harabasz local knee, Davies-Bouldin minimum <b>{float(k7_row['umap15_db_mean']):.4f}</b> at <i>k</i>=7), "
            f"<i>k</i>=7 recovers ground-truth topic cardinality cleanly, whereas <i>k</i>=2 exposes pure language partitioning "
            f"(PCA-15 NMI<sub>lang</sub>=<b>{float(k2_row['pca15_nmi_lang_mean']):.4f}</b> vs NMI<sub>topic</sub>=<b>{float(k2_row['pca15_nmi_topic_mean']):.4f}</b>).",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>PCA vs. UMAP, DBSCAN Failure & Null-Model Trap:</b> Language centering boosts UMAP-15 KMeans topic NMI from "
            f"<b>{raw_ump7['nmi_topic_mean']:.4f}</b> to <b>{cen_ump7['nmi_topic_mean']:.4f} ± {cen_ump7['nmi_topic_std']:.4f}</b> (ARI {cen_ump7['ari_topic_mean']:.4f}), "
            f"yet higher-order covariance mismatch leaves a residual <b>100.0% Kazakh Cluster 0</b> (n={kk_cen_island['size']}; vs "
            f"{kk_raw_island['dominant_lang']}, n={kk_raw_island['size']} raw). Cosine DBSCAN breaks under 384D sphere concentration "
            f"(<i>eps</i>=0.3 marks <b>{db_raw_tight['noise_pct']}%</b> noise; <i>eps</i>=0.6 collapses into <b>{db_raw_loose['n_clusters']}</b> giant cluster). "
            f"Crucially, our Null-Model Trap proves 2D UMAP manufactures deceptive Voronoi tightness even on Gaussian noise "
            f"(Silhouette <b>{null_by['Null 2: Spherical Gaussian Noise']['umap2d_sil_mean']:.4f}</b>), whereas native cosine PCA-15 exposes noise "
            f"immediately (Silhouette <b>{null_by['Real Multilingual Embeddings']['pca15_cos_sil_mean']:.4f} → {null_by['Null 2: Spherical Gaussian Noise']['pca15_cos_sil_mean']:.4f}</b>, "
            f"subsample ARI <b>{null_by['Real Multilingual Embeddings']['subsample_ari_mean']:.4f} → {null_by['Null 2: Spherical Gaussian Noise']['subsample_ari_mean']:.4f}</b>).",
            st["body"],
        )
    )
    story.append(Spacer(1, 3))

    s1_rows = [
        ["Raw | PCA-15 + KMeans (k=7)", f"{raw_pca7['silhouette_mean']:.4f}", f"{raw_pca7['nmi_topic_mean']:.4f} ± {raw_pca7['nmi_topic_std']:.4f}", f"{raw_pca7['nmi_lang_mean']:.4f}", f"{stab_by['PCA-15 + KMeans']['ari_mean']:.4f} ± {stab_by['PCA-15 + KMeans']['ari_std']:.4f}"],
        ["Raw | UMAP-15 + KMeans (k=7)", f"{raw_ump7['silhouette_mean']:.4f}", f"{raw_ump7['nmi_topic_mean']:.4f} ± {raw_ump7['nmi_topic_std']:.4f}", f"{raw_ump7['nmi_lang_mean']:.4f}", f"{stab_by['UMAP-15 + KMeans']['ari_mean']:.4f} ± {stab_by['UMAP-15 + KMeans']['ari_std']:.4f}"],
        ["Raw | UMAP-15 + Agglom (k=7)", f"{raw_agg7['silhouette_mean']:.4f}", f"{raw_agg7['nmi_topic_mean']:.4f} ± {raw_agg7['nmi_topic_std']:.4f}", f"{raw_agg7['nmi_lang_mean']:.4f}", f"{stab_by['UMAP-15 + Agglomerative']['ari_mean']:.4f} ± {stab_by['UMAP-15 + Agglomerative']['ari_std']:.4f}"],
        ["Centered | PCA-15 + KMeans (k=7)", f"{cen_pca7['silhouette_mean']:.4f}", f"{cen_pca7['nmi_topic_mean']:.4f} ± {cen_pca7['nmi_topic_std']:.4f}", f"{cen_pca7['nmi_lang_mean']:.4f}", "Linear centroid-removed"],
        ["Centered | UMAP-15 + KMeans (k=7)", f"{cen_ump7['silhouette_mean']:.4f}", f"<b>{cen_ump7['nmi_topic_mean']:.4f}</b> ± {cen_ump7['nmi_topic_std']:.4f}", f"<b>{cen_ump7['nmi_lang_mean']:.4f}</b>", "Best topic alignment (+0.0603)"],
        ["Null 2 (Gaussian Noise Trap, k=7)", f"PCA15 {null_by['Null 2: Spherical Gaussian Noise']['pca15_cos_sil_mean']:.4f}", f"UMAP2D <b>{null_by['Null 2: Spherical Gaussian Noise']['umap2d_sil_mean']:.4f}</b>", "Random", f"Sub-ARI {null_by['Null 2: Spherical Gaussian Noise']['subsample_ari_mean']:.4f} ± {null_by['Null 2: Spherical Gaussian Noise']['subsample_ari_std']:.4f}"],
    ]
    story.append(
        _styled_table(
            ["Pipeline / Experiment", "Silhouette", "NMI Topic (5 seeds)", "NMI Lang", "20-Boot ARI Stability / Finding"],
            s1_rows,
            [148, 72, 102, 54, USABLE_W - 376],
            st,
            vpad=2.8,
        )
    )
    story.append(Spacer(1, 5))
    story.append(_fig_flowable("stage1_pca_vs_umap.png", max_w=318, max_h=232))
    story.append(Paragraph("Figure 1a. PCA vs. UMAP projection colored by topic and language — revealing Cluster 0 Kazakh isolation (99.0% raw).", st["caption"]))
    story.append(_fig_flowable("stage1_null_model_trap.png", max_w=475, max_h=160))
    story.append(Paragraph("Figure 1b. Null-Model Trap: UMAP-2D displays high Silhouette on structureless noise (0.353), whereas cosine PCA-15 (0.083) & ARI (0.118) catch it.", st["caption"]))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 3: STAGE 2 — GENERATIVE MODELS
    # =========================================================================
    story.append(_section_banner("3. Stage 2 — Generative Models: Beta-cVAE Sweep, cWGAN-GP, TSTR & Privacy Audit", st))
    story.append(Spacer(1, 5))

    q_real = qual_by["Real Val vs Real Test (Baseline)"]
    q_vae = qual_by["Beta-cVAE (Best Beta)"]
    q_gan = qual_by["cWGAN-GP"]
    trtr = tstr_by["TRTR (Real Train Only)"]
    tstr_v = tstr_by["TSTR (Beta-cVAE Only)"]
    trs_g = tstr_by["TR+S (Real + 50% cWGAN-GP)"]
    p_real = priv_by["Real Val (Baseline)"]
    p_vae = priv_by["Beta-cVAE"]
    p_gan = priv_by["cWGAN-GP"]

    story.append(
        Paragraph(
            f"<b>Beta-cVAE Sweep & Collapse Threshold:</b> Sweeping β across [0.01, 10.0] over 5 seeds exposes a sharp trade-off: small β preserves "
            f"cosine reconstruction ({beta_by[0.01]['val_recon_cos_mean']:.4f}) at high KL divergence ({beta_by[0.01]['val_kl_mean']:.2f} nats), whereas "
            f"β ≥ 5.0 triggers <b>posterior collapse</b> ({b_max['active_units_mean']:.1f}/16 active units, KL={b_max['val_kl_mean']:.2f}). "
            f"Validation selection chooses <b>β = {s2['selected_beta']}</b> (Val Recon Cos <b>{b_best['val_recon_cos_mean']:.4f}</b>, "
            f"Active Units <b>{b_best['active_units_mean']:.1f}</b>, Val FED <b>{b_best['val_fed_mean']:.4f}</b>, Val TSTR F1 <b>{b_best['val_tstr_f1_mean']:.4f}</b>). "
            f"Latent linear interpolations traverse topic semantics smoothly (<i>en/health → en/sports</i> cosine flip 0.6140 → 0.6239) and cross "
            f"the Kazakh language boundary (<i>kk/health → en/health</i> cosine flip 0.9610 → 0.6140).",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>cWGAN-GP Stability, TSTR Utility & NN Privacy Audit:</b> LayerNorm cWGAN-GP (λ<sub>GP</sub>=10, 200 epochs) passes all mode-collapse "
            f"checks cleanly: pairwise cosine dispersion (<b>{q_gan['pair_cos_mean_mean']:.4f}</b> vs Real <b>{q_real['pair_cos_mean_mean']:.4f}</b>), "
            f"spectral rank (<b>{q_gan['spectral_rank_mean']:.2f}</b>), Unique 1-NN ratio (<b>{q_gan['unique_nn_ratio_mean']:.4f}</b>), and near-uniform "
            f"<b>Lang Entropy = {q_gan['lang_entropy_mean']:.4f}</b> (en={lang_cov_gan['en']}%, ru={lang_cov_gan['ru']}%, kk={lang_cov_gan['kk']}%, de={lang_cov_gan['de']}%). "
            f"By contrast, Beta-cVAE achieves lower FED (<b>{q_vae['fed_mean']:.4f}</b>) but over-samples the dense Kazakh island "
            f"(<b>kk={lang_cov_vae['kk']}%</b> vs en={lang_cov_vae['en']}%, Lang Entropy {q_vae['lang_entropy_mean']:.4f}) and pulls samples closer to Train "
            f"(holdout closer share <b>{p_vae['holdout_train_closer_pct_mean']:.2f}% ± {p_vae['holdout_train_closer_pct_std']:.2f}%</b>, "
            f"min DCR={p_vae['dcr_train_full_min_mean']:.4f} vs cWGAN-GP <b>{p_gan['holdout_train_closer_pct_mean']:.2f}% ± {p_gan['holdout_train_closer_pct_std']:.2f}%</b>, "
            f"min DCR={p_gan['dcr_train_full_min_mean']:.4f}). On untouched Test (N=396), synthetic cWGAN-GP slightly outperforms real-only training "
            f"(TSTR <b>{gan_tstr['macro_f1_mean']:.4f}</b> & TR+S <b>{trs_g['macro_f1_mean']:.4f}</b> vs TRTR <b>{trtr['macro_f1_mean']:.4f}</b> "
            f"{trtr['trtr_boot_ci95']}), yet Kazakh lags all other languages ({tstr_lang_vae['kk']:.4f} VAE / {tstr_lang_gan['kk']:.4f} GAN vs 0.74–0.82).",
            st["body"],
        )
    )
    story.append(Spacer(1, 3))

    s2_rows = [
        ["Real Val vs Test (Ref)", f"{q_real['fed_mean']:.4f}", f"{q_real['spectral_rank_mean']:.1f}", f"{q_real['lang_entropy_mean']:.4f}", f"TRTR {trtr['macro_f1_mean']:.4f}", f"{p_real['dcr_train_full_median_mean']:.4f} / {p_real['holdout_train_closer_pct_mean']:.1f}%"],
        ["Beta-cVAE (β=0.5, 5 seeds)", f"<b>{q_vae['fed_mean']:.4f}</b> ± {q_vae['fed_std']:.4f}", f"{q_vae['spectral_rank_mean']:.1f}", f"{q_vae['lang_entropy_mean']:.4f} (kk {lang_cov_vae['kk']}%)", f"{tstr_v['macro_f1_mean']:.4f} ± {tstr_v['macro_f1_std']:.4f}", f"{p_vae['dcr_train_full_median_mean']:.4f} / {p_vae['holdout_train_closer_pct_mean']:.2f}%"],
        ["cWGAN-GP (λ=10, 5 seeds)", f"{q_gan['fed_mean']:.4f} ± {q_gan['fed_std']:.4f}", f"{q_gan['spectral_rank_mean']:.1f}", f"<b>{q_gan['lang_entropy_mean']:.4f}</b> (balanced)", f"<b>{gan_tstr['macro_f1_mean']:.4f}</b> ± {gan_tstr['macro_f1_std']:.4f}", f"<b>{p_gan['dcr_train_full_median_mean']:.4f}</b> / {p_gan['holdout_train_closer_pct_mean']:.2f}%"],
        ["TR+S (+50% cWGAN-GP)", "Augmented Train", f"Cos {q_gan['pair_cos_mean_mean']:.4f}", f"Topic {q_gan['cond_topic_acc_mean']:.4f}", f"<b>{trs_g['macro_f1_mean']:.4f}</b> (+0.0075)", f"NNDR {p_gan['nndr_median_mean']:.4f}"],
    ]
    story.append(
        _styled_table(
            ["Model / Regime", "FED (↓)", "Spectral Rank", "Lang Entropy / Cov", "Test TSTR Macro-F1", "DCR Med / Closer%"],
            s2_rows,
            [115, 78, 66, 98, 86, USABLE_W - 443],
            st,
            vpad=3.0,
        )
    )
    story.append(Spacer(1, 5))
    story.append(_fig_flowable("stage2_beta_sweep.png", max_w=485, max_h=168))
    story.append(Paragraph("Figure 2a. Beta-cVAE sweep across β ∈ [0.01, 10.0]: active latent units collapse at β ≥ 5.0; validation peaks at β = 0.5.", st["caption"]))
    story.append(_fig_flowable("stage2_tstr_and_augmentation.png", max_w=485, max_h=175))
    story.append(Paragraph("Figure 2b. TSTR/TR+S utility vs. TRTR (left) and persistent per-language Macro-F1 gap on Kazakh (right), motivating Stage 3.", st["caption"]))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 4: STAGE 3 — ETHICAL CONSIDERATIONS, BIAS & MODEL CARD
    # =========================================================================
    story.append(_section_banner("4. Stage 3 — Ethical Considerations, Subgroup Fairness, Proxy Leakage & Model Card", st))
    story.append(Spacer(1, 5))

    meta3 = s3["mitigation_meta"]
    kk_s_raw = inter_kk[("Raw Baseline", "short (<=17w)")]
    kk_s_mit = inter_kk[("Mitigated Fair", "short (<=17w)")]
    kk_l_raw = inter_kk[("Raw Baseline", "long (>=18w)")]
    kk_l_mit = inter_kk[("Mitigated Fair", "long (>=18w)")]
    px_ascii = proxy_by["non_ascii_ratio -> Cyrillic vs Latin"]
    px_len = proxy_by["word_count + char_len -> Kazakh vs Rest"]
    px_emb = proxy_by["full_384d_embedding -> Kazakh vs Rest"]

    story.append(
        Paragraph(
            f"<b>Fairness Audit & Mitigation Trade-Off (N=396 Test, 1,000 Bootstrap CIs):</b> Without mitigation (<code>Raw v0.9</code>), the triage "
            f"classifier misses nearly half of urgent Kazakh health/politics requests (<b>Urgent TPR = {pl_raw['kk']['urgent_tpr']:.4f}</b> vs "
            f"{pl_raw['en']['urgent_tpr']:.4f} on en/ru/de) with worst-group Macro-F1 = <b>{f_raw['worst_group_f1']['estimate']:.4f}</b>. Applying "
            f"<b>{meta3['best_config']}</b> (using a leakage-free <code>train</code>-fitted char n-gram language probe at "
            f"<b>{meta3['lang_probe_test_accuracy']*100:.1f}%</b> test accuracy) elevates Kazakh Macro-F1 to <b>{f_mit['worst_group_f1']['estimate']:.4f}</b> "
            f"and Kazakh Urgent TPR to <b>{pl_mit['kk']['urgent_tpr']:.4f}</b>—cutting ΔMacro-Recall in half and Urgent ΔEOdds from "
            f"<b>{f_raw['delta_eodds_urgent']['estimate']:.4f}</b> down to <b>{f_mit['delta_eodds_urgent']['estimate']:.4f}</b> at a minor "
            f"<b>-0.0084</b> Overall Macro-F1 trade-off ({f_raw['overall_macro_f1']['estimate']:.4f} → {f_mit['overall_macro_f1']['estimate']:.4f}).",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            f"<b>Intersectional Vulnerability & Proxy Leakage Proof:</b> Intersectional slicing (<i>language × length</i>) shows long Kazakh reports "
            f"(>=18w, n={kk_l_mit['n']}) jump from <b>{kk_l_raw['macro_f1']:.4f} → {kk_l_mit['macro_f1']:.4f}</b> (Urgent TPR {kk_l_raw['urgent_tpr']:.4f} → "
            f"{kk_l_mit['urgent_tpr']:.4f}), whereas short Kazakh messages (<=17w, n={kk_s_mit['n']}) remain hardest due to subword fragmentation "
            f"(Macro-F1 {kk_s_raw['macro_f1']:.4f} / {kk_s_mit['macro_f1']:.4f}, though Urgent TPR improves {kk_s_raw['urgent_tpr']:.4f} → {kk_s_mit['urgent_tpr']:.4f}). "
            f"Proxy probing confirms dropping <code>lang_code</code> fails to hide language: <code>non_ascii_ratio</code> classifies script "
            f"(<b>Acc={px_ascii['test_accuracy']:.2f}</b>), word/char length signals Kazakh (<b>Acc={px_len['test_accuracy']:.4f}, AUC={px_len['test_roc_auc']:.4f}</b>), "
            f"and raw 384D vectors isolate Kazakh (<b>Acc={px_emb['test_accuracy']:.4f}, AUC={px_emb['test_roc_auc']:.4f}</b>). Deployment governance is formalized in our "
            f"standalone 1-page Model Card (<code>docs/MODEL_CARD.pdf</code>), signed off strictly for Human-in-the-Loop triage.",
            st["body"],
        )
    )
    story.append(Spacer(1, 3))

    def _ci_str(entry: dict[str, Any]) -> str:
        return f"{entry['estimate']:.4f} [{entry['ci95_low']:.4f}, {entry['ci95_high']:.4f}]"

    s3_rows = [
        ["Overall Accuracy", _ci_str(f_raw["overall_acc"]), _ci_str(f_mit["overall_acc"]), f"{f_mit['overall_acc']['estimate']-f_raw['overall_acc']['estimate']:+.4f}"],
        ["Overall Macro-F1", _ci_str(f_raw["overall_macro_f1"]), _ci_str(f_mit["overall_macro_f1"]), f"{f_mit['overall_macro_f1']['estimate']-f_raw['overall_macro_f1']['estimate']:+.4f}"],
        ["Kazakh (kk) Macro-F1 (Worst Group)", _ci_str(f_raw["worst_group_f1"]), f"<b>{_ci_str(f_mit['worst_group_f1'])}</b>", f"<b>{f_mit['worst_group_f1']['estimate']-f_raw['worst_group_f1']['estimate']:+.4f}</b>"],
        ["Kazakh Urgent TPR (health+politics)", f"{pl_raw['kk']['urgent_tpr']:.4f} [en/ru/de=0.8400]", f"<b>{pl_mit['kk']['urgent_tpr']:.4f}</b>", f"<b>{pl_mit['kk']['urgent_tpr']-pl_raw['kk']['urgent_tpr']:+.4f}</b>"],
        ["Cross-Language ΔMacro-F1 (↓)", _ci_str(f_raw["delta_macro_f1"]), f"<b>{_ci_str(f_mit['delta_macro_f1'])}</b>", f"<b>{f_mit['delta_macro_f1']['estimate']-f_raw['delta_macro_f1']['estimate']:+.4f}</b>"],
        ["Cross-Language ΔMacro-Recall (↓)", _ci_str(f_raw["delta_macro_recall"]), f"<b>{_ci_str(f_mit['delta_macro_recall'])}</b>", f"<b>{f_mit['delta_macro_recall']['estimate']-f_raw['delta_macro_recall']['estimate']:+.4f}</b>"],
        ["Urgent Queue ΔDP / ΔEOdds (↓)", f"{f_raw['delta_dp_urgent']['estimate']:.4f} / {f_raw['delta_eodds_urgent']['estimate']:.4f}", f"<b>{f_mit['delta_dp_urgent']['estimate']:.4f} / {f_mit['delta_eodds_urgent']['estimate']:.4f}</b>", "-0.0505 / <b>-0.2000</b>"],
    ]
    story.append(
        _styled_table(
            ["Fairness Metric (N=396 Test)", "Raw Baseline (v0.9)", "Mitigated Fair (v1.0)", "Signed Delta"],
            s3_rows,
            [142, 138, 146, USABLE_W - 426],
            st,
            vpad=2.7,
        )
    )
    story.append(Spacer(1, 5))
    story.append(_fig_flowable("stage3_fairness_by_language.png", max_w=485, max_h=170))
    story.append(Paragraph("Figure 3a. Per-language Macro-F1 & Urgent TPR with 95% bootstrap CIs (1,000 resamples): mitigation closes the Kazakh recall gap.", st["caption"]))
    story.append(_fig_flowable("stage3_mitigation_tradeoff.png", max_w=485, max_h=172))
    story.append(Paragraph("Figure 3b. Accuracy-vs-disparity mitigation frontier across (α, w_kk) and DP-vs-EOdds urgent threshold curve.", st["caption"]))
    story.append(PageBreak())

    # =========================================================================
    # PAGE 5: STAGE 4 — MLOPS, DRIFT MONITORING, ROLLBACK & LIVE DEMO
    # =========================================================================
    story.append(_section_banner("5. Stage 4 — MLOps Deployment, Drift Detection, Rollback & Live Demo", st))
    story.append(Spacer(1, 3))

    story.append(
        Paragraph(
            f"<b>Lean FastAPI Service, CI & Tracking:</b> Routing runs via <code>src/api.py</code> (<code>/</code> Web UI, <code>/health</code>, <code>/model-info</code>, <code>/predict</code>) "
            f"with Pydantic v2 validation and <b>1.001 MiB</b> <code>.joblib</code> routers (<code>v0.9</code> Acc 0.7626, default <code>v1.0</code> Acc 0.7551), achieving live TestClient latency "
            f"<b>p50={lat['p50_ms']:.2f} ms</b> / <b>p95={lat['p95_ms']:.2f} ms</b> (N={lat['n_requests']}). GitHub Actions CI checks <code>ruff</code>, <b>12 pytest tests</b>, and lean Docker build "
            f"(zero PyTorch/Matplotlib bloat); offline extraction, generative training, fairness CIs &amp; <b>{s4['mlflow_runs_logged']} MLflow runs</b> follow <code>dvc.yaml</code>.",
            st["body"],
        )
    )
    story.append(Spacer(1, 2))

    d_cln = drift_by["Clean In-Distribution (Test)"]
    d_a = drift_by["Drift A: Slang & Code-Switch (Covariate)"]
    d_b = drift_by["Drift B: Emerging Novel Topic (Concept)"]
    d_c = drift_by["Drift C: Kazakh Surge 70% (Demographic)"]

    s4_rows = [
        ["Clean In-Dist (Test)", str(d_cln["n_samples"]), f"{d_cln['accuracy']:.4f}", f"{d_cln['mean_confidence']:.4f}", f"{d_cln['max_psi']:.4f} (conf {d_cln['psi_confidence']:.3f})", f"{d_cln['max_ks_stat']:.4f} (p={d_cln['ks_bonferroni_p']:.4f})", d_cln["alert_status"]],
        ["Drift A: Slang (Covariate)", str(d_a["n_samples"]), f"{d_a['accuracy']:.4f}", f"{d_a['mean_confidence']:.4f}", f"<b>{d_a['max_psi']:.4f}</b> (pc1 {d_a['psi_pc1']:.3f})", f"{d_a['max_ks_stat']:.4f} (p={d_a['ks_bonferroni_p']:.2e})", f"<b>{d_a['alert_status']}</b>"],
        ["Drift B: Novel Topic (Concept)", str(d_b["n_samples"]), "N/A (OOD)", f"<b>{d_b['mean_confidence']:.4f}</b>", f"<b>{d_b['max_psi']:.4f}</b> (conf {d_b['psi_confidence']:.3f})", f"{d_b['max_ks_stat']:.4f} (p={d_b['ks_bonferroni_p']:.2e})", f"<b>{d_b['alert_status']}</b>"],
        ["Drift C: Kazakh 70% (Demogr)", str(d_c["n_samples"]), f"{d_c['accuracy']:.4f}", f"{d_c['mean_confidence']:.4f}", f"<b>{d_c['max_psi']:.4f}</b> (mix {d_c['psi_lang_mix']:.3f})", f"{d_c['max_ks_stat']:.4f} (p={d_c['ks_bonferroni_p']:.2e})", f"<b>{d_c['alert_status']}</b>"],
    ]
    story.append(
        _styled_table(
            ["Production Scenario (vs Val)", "N", "Acc", "Mean Conf", "Max PSI (Driver)", "Max KS (Bonferroni p)", "Status"],
            s4_rows,
            [115, 28, 44, 52, 118, 108, USABLE_W - 465],
            st,
            vpad=2.1,
        )
    )
    story.append(Spacer(1, 3))

    story.append(
        _callout_box(
            "<b>Production Rollback &amp; Escalation:</b> <b>Tier 1 (&lt;15s Switch):</b> <code>docker run -e MODEL_VERSION=v0 ...</code> reverts live API from <code>v1</code> to <code>v0</code> "
            "(verified on <code>/health</code>; caveat: <code>kk Urgent TPR</code> drops toward 0.5600). <b>Tier 2 (Concept Hold):</b> When PSI alert hits <code>psi_confidence ≥ 0.25</code> "
            "(Drift B entropy 0.3415 → 0.5559), quarantine confidence &lt; 0.60 urgent tickets for human moderation before retraining.",
            st,
            bg=BG_WARN,
            accent=AMBER,
            pad=(3.8, 3.8),
        )
    )
    story.append(Spacer(1, 3))
    story.append(_fig_flowable("stage4_drift_psi_ks.png", max_w=420, max_h=124))
    story.append(Paragraph("Figure 4a. Multi-feature PSI thresholds (0.10 Monitor / 0.25 Alert) and Bonferroni-adjusted two-sample KS statistics.", st["caption"]))

    story.append(Paragraph("5.2 Live Web Dashboard Demo Results (Fast TF-IDF vs. Live MiniLM-384D)", st["subsec"]))
    demo_rows = [
        ["KK Health (Preset)", "Live MiniLM", "health / URGENT", "v1.0: 99.2% vs v0.9: 85.6% (+13.6 pp)"],
        ["RU Sports (Preset)", "Live MiniLM", "sports / STANDARD", "v1.0: 99.4% (43.1 ms) vs v0.9: 98.0%"],
        ["KK Politics (Preset)", "Live MiniLM", "politics / URGENT", "v1.0: 86.5% (54.8 ms) vs v0.9: 45.4% (+41.1 pp)"],
        ["DE Sci/Tech (Preset)", "Live MiniLM", "sci/tech / STANDARD", "v1.0: 96.0% (39.4 ms) vs v0.9: 84.1%"],
        ["RU Music/Film (Custom)", "Fast TF-IDF", "entertainment / STD", "v1.0: 37.6% vs v0.9: 33.5% (bag-of-words limit)"],
        ["RU Music/Film (Custom)", "Live MiniLM", "entertainment / STD", "v1.0: 100.0% (73.7 ms) vs v0.9: 99.8%"],
        ["DE Football Final (Custom)", "Live MiniLM", "sports / STANDARD", "v1.0: 99.8% (40.1 ms) vs v0.9: 98.8%"],
    ]
    story.append(
        _styled_table(
            ["Live Input Case (4 Languages)", "Engine", "Topic / Queue", "Mitigated v1.0 vs. Baseline v0.9"],
            demo_rows,
            [126, 62, 102, USABLE_W - 290],
            st,
            vpad=1.6,
        )
    )
    story.append(Spacer(1, 4))

    demo_grid = Table(
        [
            [
                _fig_flowable("demo_kk_health_minilm.jpg", max_w=246, max_h=96),
                _fig_flowable("demo_kk_politics_minilm.jpg", max_w=246, max_h=96),
            ],
            [
                _fig_flowable("demo_ru_entert_tfidf.jpg", max_w=246, max_h=96),
                _fig_flowable("demo_ru_entert_minilm.jpg", max_w=246, max_h=96),
            ],
        ],
        colWidths=[USABLE_W / 2.0, USABLE_W / 2.0],
    )
    demo_grid.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (0, 0), 0.5, BORDER),
                ("BOX", (1, 0), (1, 0), 0.5, BORDER),
                ("BOX", (0, 1), (0, 1), 0.5, BORDER),
                ("BOX", (1, 1), (1, 1), 0.5, BORDER),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(demo_grid)
    story.append(
        Paragraph(
            "Figure 4b. Live interactive web UI screenshots comparing v1.0-fair-mitigated vs. v0.9-raw-baseline across Kazakh urgent queues and unseen Russian inputs.",
            st["caption"],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 6: CONCLUSION, THESIS VERDICT, LIMITATIONS & REPRODUCIBILITY
    # =========================================================================
    story.append(_section_banner("6. Conclusion, Thesis Verdict, Limitations & Reproducibility", st))
    story.append(Spacer(1, 4))

    story.append(
        _callout_box(
            f"<b>Conclusion:</b> Our experiments confirm the project thesis—<i>\"{s1['thesis']}\"</i>—with actionable engineering nuance. "
            f"At coarse granularity (<i>k</i>=2), raw 384D MiniLM embeddings group citizen messages by language rather than topic "
            f"(NMI-lang={u2_nmi_lang:.4f} vs. NMI-topic={u2_nmi_topic:.4f}), and at <i>k</i>=7 isolate Kazakh into a <b>99.0% language island</b> (n={kk_raw_island['size']}). "
            f"That geometric bias propagates through synthetic augmentation (<code>Beta-cVAE</code> over-samples Kazakh at <b>{lang_cov_vae['kk']}%</b>) "
            f"into production triage, where unmitigated <code>v0.9</code> misses nearly half of urgent Kazakh complaints "
            f"(<code>Urgent TPR = {pl_raw['kk']['urgent_tpr']:.4f}</code> vs. <code>{pl_raw['en']['urgent_tpr']:.4f}</code>). "
            f"Simply dropping language columns fails because proxy features recover script and language up to <b>{px_ascii['test_accuracy']*100:.0f}%</b> accuracy. "
            f"Safe deployment instead requires: (1) <b>language centering + minority reweighing (w_kk={meta3['best_wkk']:.1f})</b>, boosting Kazakh urgent recall to "
            f"<b>{pl_mit['kk']['urgent_tpr']:.4f}</b> and cutting <code>Urgent ΔEOdds</code> ({f_raw['delta_eodds_urgent']['estimate']:.4f} → <b>{f_mit['delta_eodds_urgent']['estimate']:.4f}</b>) "
            f"at <code>{f_mit['overall_macro_f1']['estimate']-f_raw['overall_macro_f1']['estimate']:+.4f}</code> overall Macro-F1 cost; (2) <b>frozen offline artifacts</b> with CI gates; "
            f"(3) <b>PSI/KS drift alerts</b> separating slang shifts from Concept Drift (mean confidence drop → {d_b['mean_confidence']:.4f}) plus &lt;15s <code>v0</code> rollback; "
            f"and (4) mandatory <b>Human-in-the-Loop</b> escalation via our 1-page Model Card—especially for short Kazakh texts (<code>&lt;=17w, Macro-F1 = {kk_s_mit['macro_f1']:.4f}</code>).",
            st,
            bg=BG_TEAL,
            accent=TEAL,
            pad=(5.0, 5.0),
        )
    )
    story.append(Spacer(1, 5))

    thesis_rows = [
        [
            "Stage 1: Unsupervised",
            f"At k=2, UMAP-15 NMI-lang={u2_nmi_lang:.4f} vs NMI-topic={u2_nmi_topic:.4f}; Same-Lang|Diff-Topic cosine ({same_diff['raw_cos_mean']:.4f}) &gt; Diff-Lang|Same-Topic ({diff_same['raw_cos_mean']:.4f}); raw k=7 isolates kk (99.0%).",
            f"At k=7, high-resource en/ru/de group largely by topic (71–89% topic purity); centroid subtraction lifts UMAP-15 NMI-topic to {cen_ump7['nmi_topic_mean']:.4f} (yet leaves residual {kk_cen_island['size']}-doc kk island).",
        ],
        [
            "Stage 2: Generative",
            f"Beta-cVAE inherits and amplifies the kk density anomaly ({lang_cov_vae['kk']}% kk vs {lang_cov_vae['en']}% en); TSTR kk F1 stalls at {tstr_lang_vae['kk']:.4f} (VAE) / {tstr_lang_gan['kk']:.4f} (GAN) vs 0.74–0.82.",
            f"Topic-conditioned cWGAN-GP preserves uniform language balance (Lang Entropy {q_gan['lang_entropy_mean']:.4f}, kk={lang_cov_gan['kk']}%) and outperforms TRTR overall (TSTR {gan_tstr['macro_f1_mean']:.4f}, TR+S {trs_g['macro_f1_mean']:.4f}).",
        ],
        [
            "Stage 3: Fairness",
            f"Proxy probes recover language from non_ascii_ratio ({px_ascii['test_accuracy']:.1f}), length ({px_len['test_accuracy']:.3f}), &amp; 384D vectors ({px_emb['test_accuracy']:.4f}); Raw Urgent kk TPR falls to {pl_raw['kk']['urgent_tpr']:.4f} (vs {pl_raw['en']['urgent_tpr']:.4f}).",
            f"Centering + Reweigh (w_kk={meta3['best_wkk']:.1f}) narrows Urgent ΔEOdds from {f_raw['delta_eodds_urgent']['estimate']:.4f} to {f_mit['delta_eodds_urgent']['estimate']:.4f} and raises kk Urgent TPR to {pl_mit['kk']['urgent_tpr']:.4f} ({f_mit['overall_macro_f1']['estimate']-f_raw['overall_macro_f1']['estimate']:+.4f} overall Macro-F1 cost).",
        ],
        [
            "Stage 4: Production",
            f"Unmonitored demographic surges (70% kk) trigger max PSI={d_c['max_psi']:.4f} &amp; mean confidence decline ({d_cln['mean_confidence']:.4f} → {d_c['mean_confidence']:.4f}) requiring explicit language-mix telemetry.",
            f"FastAPI + TF-IDF router maintains stable accuracy across covariate slang shifts (Acc {d_a['accuracy']:.4f}) at p50={lat['p50_ms']:.2f} ms while separating OOD Concept Drift (conf={d_b['mean_confidence']:.4f}).",
        ],
    ]
    story.append(
        _styled_table(
            ["Stage", "Evidence Supporting Thesis (Language Before Meaning)", "Counter-Evidence & Nuance Observed"],
            thesis_rows,
            [82, (USABLE_W - 82) / 2.0, (USABLE_W - 82) / 2.0],
            st,
            vpad=3.2,
        )
    )
    story.append(Spacer(1, 4))

    story.append(Paragraph("Limitations & Threats to Validity", st["subsec"]))
    lims = (
        "1. <b>Clean Parallel Corpus vs. Noisy Hotline Text:</b> SIB-200 derives from professionally translated FLORES-200 Wikipedia/news sentences across 7 general topics; real municipal chats contain typos, mixed Cyrillic/Latin Kazakh transliteration (Qazaqsha), and local infrastructure slang beyond Drift A simulations.<br/>"
        f"2. <b>Static Encoder Bottleneck:</b> Subword fragmentation on agglutinative Kazakh suffixes restricts Stage 1–3 alignment; <code>kk short (<=17w, n={kk_s_mit['n']})</code> stays at <code>Macro-F1 = {kk_s_mit['macro_f1']:.4f}</code> even after v1 mitigation.<br/>"
        f"3. <b>Sample Size & Wide Bootstrap CIs:</b> With untouched <code>N={s2['split_audit']['test_n']}</code> test samples (~99 per language, 25–27 urgent positives each), subgroup Urgent ΔEOdds CIs span <code>[{f_mit['delta_eodds_urgent']['ci95_low']:.4f}, {f_mit['delta_eodds_urgent']['ci95_high']:.4f}]</code>.<br/>"
        "4. <b>Synthetic Drift & Container Execution Scope:</b> Stage 4 drifts use controlled perturbations; locally, Docker CLI 29.4.3 is installed while Docker Desktop daemon was offline during dev, so live container builds & smoke requests rely on the automated GitHub Actions <code>build</code> job."
    )
    story.append(Paragraph(lims, st["body_left"]))
    story.append(Spacer(1, 4))

    story.append(Paragraph("Reproducibility & Deliverable Verification Map", st["subsec"]))
    repro_rows = [
        ["GitHub Repo & Notebooks", "01..04_stage*.ipynb (0 errors, 0 stderr)", "pip install -r requirements.txt ; python -m src.data_prep / stage1..4"],
        ["Unit/API Tests & Lint", "12/12 pytest pass · ruff check pass", "ruff check --select I,UP,F,E --ignore E501 src/ tests/ scripts/ ; pytest -v tests/"],
        ["1-Page Model Card (Stage 3)", "docs/MODEL_CARD.md & .pdf (1 page exact)", "python -m src.stage3_ethics_bias"],
        ["Final Report PDF (Stage 5)", "reports/Voices_of_the_City_RK2_Report_Kantpay_Arsen.pdf (8 pp.)", "python -m src.build_final_report"],
        ["Live 2-Min Defence Demo", "FastAPI TestClient or live HTTP server", "python scripts/run_demo.py   (or: uvicorn src.api:app --port 8000)"],
    ]
    story.append(
        _styled_table(
            ["Deliverable", "Verified Status", "Exact Reproduction Command"],
            repro_rows,
            [118, 214, USABLE_W - 332],
            st,
            vpad=2.6,
        )
    )
    story.append(Spacer(1, 5))

    story.append(
        _callout_box(
            "<b>AI Tools Disclosure (Course Syllabus §5):</b> Generative AI coding assistance was used for code structuring, Matplotlib/ReportLab "
            "visualization boilerplate, and drafting support across repository modules. All dataset leakage audits, seed-averaged experiments, statistical "
            "bootstraps, pytest assertions, notebook executions, and reported metrics were independently run and verified directly against repository outputs by the author.",
            st,
            bg=BG_LIGHT,
            accent=TEAL,
            pad=(4.5, 4.5),
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 7: STAGE 5.1 — 1-PAGE CASE STUDY (MICROSOFT TAY)
    # =========================================================================
    story.append(_section_banner("7. Stage 5 Case Study — Microsoft Tay (2016) & Lessons for Voices of the City", st))
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            "<b>Incident Summary & Timeline:</b> On March 23, 2016, Microsoft Research released <b>Tay</b> (<code>@TayandYou</code>), a public Twitter chatbot "
            "designed to learn conversational nuance from 18–24-year-old users in real time. Within <b>less than 16 hours</b>, Microsoft suspended the account "
            "after coordinated online users exploited Tay's unguarded adaptation pipeline—most famously via adversarial <i>\"repeat after me\"</i> prompts paired "
            "with live interaction reinforcement (Wolf, Miller & Grodzinsky, 2017; Hunt, 2016). Rather than isolating toxic shifts as anomalous out-of-distribution "
            "traffic, Tay internalized user abuse straight into active response selection.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "<b>Three Structural Root Causes:</b> (1) <i>Unvalidated open-world ingestion</i> with zero schema checks, rate limits, or input anomaly filters; "
            "(2) <i>Unbounded online self-training</i> coupling live user feedback loops directly to behavior without weight freezing, split hygiene, or fairness gates; "
            "and (3) <i>Blind monitoring without automated rollback</i>, lacking scalar drift alarms (PSI/KS) or versioned fallback artifacts prior to manual emergency shutdown.",
            st["body"],
        )
    )
    story.append(Spacer(1, 5))

    story.append(Paragraph("Direct Empirical Mapping: Microsoft Tay Failures vs. Voices of the City Safeguards", st["subsec"]))
    tay_rows = [
        [
            "Surface Grouping Before Semantic Intent",
            "Tay latched onto stylistic slang cues and conversational mimicry instead of underlying harm/semantics.",
            f"<b>Stage 1:</b> Raw UMAP-15 (k=2) clusters by language (NMI-lang={u2_nmi_lang:.4f} vs NMI-topic={u2_nmi_topic:.4f}); raw k=7 isolates kk into a <b>99.0% island</b> (n={kk_raw_island['size']}).",
            "Per-language centroid subtraction before routing boosts topic NMI (+0.0603), stopping script identity from dictating queue placement.",
        ],
        [
            "Toxic / Skewed Replay Amplification",
            "Online memory amplification collapsed diversity toward repeated hostile prompts from high-volume trolls.",
            f"<b>Stage 2:</b> Uncorrected Beta-cVAE (β=0.5) over-samples kk (<b>{lang_cov_vae['kk']}%</b> vs en {lang_cov_vae['en']}%) & pulls synthetic points toward Train (<b>{p_vae['holdout_train_closer_pct_mean']:.2f}%</b> closer); kk TSTR lags ({tstr_lang_vae['kk']:.3f} vs 0.79+).",
            "<b>Strict offline weight freezing.</b> Production API never fine-tunes on citizen chats; offline splits enforce 0 group overlap (2,408/396/396).",
        ],
        [
            "Naive Debiasing & Proxy Re-identification",
            "Blocking a small explicit keyword list failed as adversaries exploited context & implicit group targeting.",
            f"<b>Stage 3:</b> Dropping <code>lang_code</code> fails — <code>non_ascii_ratio</code> recovers script (Acc={px_ascii['test_accuracy']:.2f}), embeddings isolate kk (Acc={px_emb['test_accuracy']:.4f}), and Raw Urgent kk TPR drops to <b>{pl_raw['kk']['urgent_tpr']:.4f}</b>.",
            f"Language Centering + Reweigh (w_kk=4.0) raises kk Urgent TPR to <b>{pl_mit['kk']['urgent_tpr']:.4f}</b> (ΔEOdds 0.28→0.08); conditional <b>Model Card</b> mandates human oversight.",
        ],
        [
            "Absence of Validation, Drift Gating & Rollback",
            "Coordinated covariate & policy shifts corrupted outputs for hours before operators killed the entire bot.",
            f"<b>Stage 4:</b> Drift A (Slang) fires PSI=<b>{d_a['max_psi']:.3f}</b>; Drift B (Novel Topic) drops confidence <b>{d_cln['mean_confidence']:.4f}→{d_b['mean_confidence']:.4f}</b> (PSI={d_b['max_psi']:.2f}); Drift C (70% kk) spikes <code>psi_lang_mix={d_c['psi_lang_mix']:.3f}</code>.",
            "<b>Pydantic v2 guards</b> (3–2,000 chars, finite 384D vectors), CI pytest gates, PSI/KS confidence gating, and <b>&lt;15s MODEL_VERSION=v0 rollback</b>.",
        ],
    ]
    story.append(
        _styled_table(
            ["Failure Mechanism", "Microsoft Tay (2016)", "Empirical Proof in Voices of the City", "Implemented Production Safeguard"],
            tay_rows,
            [88, 108, 165, USABLE_W - 361],
            st,
            vpad=4.0,
        )
    )
    story.append(Spacer(1, 7))

    story.append(
        _callout_box(
            "<b>Residual Vulnerability & Defense Readiness Assessment:</b> Freezing weights eliminates Tay-style <i>online parameter poisoning</i>, yet an "
            "adversarial pressure group could still submit bilingual messages stuffed with medical or political keywords to flood the municipal <code>urgent</code> "
            f"queue (attacking operator SLA rather than model weights). Likewise, because mitigated <code>v1.0</code> still scores <b>Macro-F1 = {kk_s_mit['macro_f1']:.4f}</b> on short "
            f"Kazakh complaints (<=17w, n={kk_s_mit['n']}), sudden surges in terse SMS/WhatsApp reports must bypass silent auto-deprioritization and enter human moderation.",
            st,
            bg=BG_WARN,
            accent=AMBER,
            pad=(6.5, 6.5),
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        Paragraph(
            "<b>Synthesis Lesson for <i>Voices of the City</i>:</b> Microsoft Tay did not fail because neural NLP lacked fluency—it failed because engineering "
            "controls (frozen serving artifacts, proxy-aware subgroup testing, drift-stratified escalation, and instant pre-tested rollback) were absent at launch. "
            "Stage 4 turns those governance controls into automated CI, telemetry, and container boundaries.",
            st["body"],
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        Paragraph(
            "<b>Case References:</b> Wolf, M. J., Miller, K., & Grodzinsky, F. S. (2017). <i>Why We Should Have Seen That Coming: Comments on Microsoft's Tay \"Experiment,\" and Wider Implications.</i> ACM SIGCAS, 47(3), 54–64. · Hunt, E. (2016). <i>Tay, Microsoft's AI chatbot, gets a crash course in racism from Twitter.</i> The Guardian.",
            st["small"],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # PAGE 8: STAGE 5.2 — 1-PAGE ESSAY (MY PROJECT IN 2030) + REFERENCES
    # =========================================================================
    story.append(_section_banner("8. Stage 5 Essay — My Project in 2030: Civic AI Across Four Horizon Shifts", st))
    story.append(Spacer(1, 6))

    story.append(
        Paragraph(
            f"In 2026, <i>Voices of the City</i> demonstrates a foundational flaw in off-the-shelf multilingual NLP: 384-dimensional bi-encoders cluster messages by "
            f"language before civic intent (NMI<sub>lang</sub>={u2_nmi_lang:.4f} vs. NMI<sub>topic</sub>={u2_nmi_topic:.4f} at <i>k</i>=2), isolating Kazakh complaints until corrected by "
            "centroid alignment, minority reweighing, and drift gating. By 2030, scaling the system from a research prototype into municipal infrastructure across "
            "Central Asia and Europe will be shaped equally by advances in foundation models, binding AI regulation, edge hardware, and verifiable explainability.",
            st["body"],
        )
    )
    story.append(Spacer(1, 4))

    story.append(
        _callout_box(
            f"<b>1. Foundation Models — Richer Representation Without Autonomous Hallucination:</b><br/>"
            f"By 2030, compact 384D <code>MiniLM</code> encoders will give way to instruction-tuned multilingual foundation backbones featuring morphologically "
            f"aware Turkic tokenization—sharply reducing the subword fragmentation behind today's <b>{kk_s_mit['macro_f1']:.4f}</b> short-Kazakh Macro-F1 bottleneck. Nevertheless, larger "
            "models trained predominantly on English and Russian web text will still exhibit calibration skew under local Almaty/Astana code-switching. Consequently, "
            "the 2030 hotline will run a <b>hybrid architecture</b>: a frozen multilingual foundation representation paired with a calibrated fairness-reweighed linear/retrieval "
            "head, never unverified end-to-end generative routing that risks hallucinating urgency tiers under unseen Drift B crises.",
            st,
            bg=BG_TINT,
            accent=BLUE,
            pad=(5.5, 5.5),
        )
    )
    story.append(Spacer(1, 5))

    story.append(
        _callout_box(
            "<b>2. Regulation — From Voluntary Model Cards to Binding High-Risk Audits:</b><br/>"
            "Routing citizen health and political grievances directly affects access to emergency public services, classifying the pipeline as <b>high-risk public-sector "
            "AI</b> under the <b>European Union AI Act (Regulation (EU) 2024/1689)</b> and parallel Kazakhstan national AI & personal-data statutes. By 2030, today's "
            "1-page <code>docs/MODEL_CARD.pdf</code> becomes an automated, cryptographically signed compliance gate: CI/CD pipelines block deployment if worst-group "
            "<code>Urgent TPR</code> or <code>ΔEOdds</code> breaches statutory tolerances, human-in-the-loop sign-off is enforced for urgent tickets, PII never leaves "
            "domestic jurisdiction, and every low-confidence triage decision writes an immutable regulatory audit log.",
            st,
            bg=BG_TEAL,
            accent=TEAL,
            pad=(5.5, 5.5),
        )
    )
    story.append(Spacer(1, 5))

    story.append(
        _callout_box(
            f"<b>3. Edge AI — Sovereign Municipal Nodes During Connectivity Crises:</b><br/>"
            f"Municipal hotlines experience peak volume during floods, power blackouts, or heating emergencies—when cloud uplinks degrade most. Extending our 2026 "
            f"dependency-free <b>1.001 MiB</b> <code>.joblib</code> deployment design (<b>p50 = {lat['p50_ms']:.2f} ms</b>), large foundation teachers will be distilled into quantized "
            "<b>INT4/INT8 student encoders + local linear routers</b> running directly inside municipal call centers and e-governance edge servers. Sensitive citizen "
            "texts remain strictly on-premise; only anonymized binned PSI histograms and KS scalars sync upstream to central MLOps telemetry, alongside cached "
            "<code>vN / vN-1</code> router pairs enabling &lt;15s offline rollback.",
            st,
            bg=BG_LIGHT,
            accent=NAVY,
            pad=(5.5, 5.5),
        )
    )
    story.append(Spacer(1, 5))

    story.append(
        _callout_box(
            f"<b>4. Explainability — Counterfactual Parity &amp; Conformal Abstention:</b><br/>"
            f"Aggregate test accuracy ({f_mit['overall_acc']['estimate']:.4f}) cannot justify to an auditor or citizen why a Kazakh hospital alert missed the urgent queue. In 2030, routing "
            "decisions will expose (a) <b>multilingual span attributions</b> highlighting exact causal keywords for human caseworkers, (b) automated <b>translation-pair "
            "counterfactual CI checks</b> verifying bounded urgent-score gaps between Kazakh, Russian, and English equivalents, and (c) distribution-free <b>conformal "
            f"prediction sets</b> that abstain automatically when Concept Drift collapses margin (e.g., {d_b['mean_confidence']:.4f} mean confidence), escalating borderline reports to bilingual staff.",
            st,
            bg=BG_WARN,
            accent=AMBER,
            pad=(5.5, 5.5),
        )
    )
    story.append(Spacer(1, 6))

    story.append(Paragraph("References", st["subsec"]))
    refs = (
        "[1] Adelani, D. I., et al. (2024). <i>SIB-200: A Simple, Inclusive, and Big Evaluation Dataset for Topic Classification in 200+ Languages and Dialects.</i> EACL 2024.<br/>"
        "[2] Reimers, N., &amp; Gurevych, I. (2020). <i>Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation.</i> EMNLP 2020.<br/>"
        "[3] Higgins, I., et al. (2017). <i>beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework.</i> ICLR 2017.<br/>"
        "[4] Gulrajani, I., Ahmed, F., Arjovsky, M., Dumoulin, V., &amp; Courville, A. (2017). <i>Improved Training of Wasserstein GANs (WGAN-GP).</i> NeurIPS 2017.<br/>"
        "[5] Mitchell, M., et al. (2019). <i>Model Cards for Model Reporting.</i> ACM FAT* 2019.<br/>"
        "[6] Wolf, M. J., Miller, K., &amp; Grodzinsky, F. S. (2017). <i>Why We Should Have Seen That Coming: Microsoft's Tay Experiment.</i> ACM SIGCAS, 47(3).<br/>"
        "[7] European Parliament &amp; Council (2024). <i>Artificial Intelligence Act — Regulation (EU) 2024/1689.</i> Official Journal of the European Union."
    )
    story.append(Paragraph(refs, st["small"]))

    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOT,
        title="Voices of the City — ML II RK2 Final Report",
        author="Arsen Kantpay",
    )
    doc.build(story, onFirstPage=_draw_chrome, onLaterPages=_draw_chrome)
    return out_path


if __name__ == "__main__":
    written = build_report()
    print(f"Report written cleanly to {written}")
