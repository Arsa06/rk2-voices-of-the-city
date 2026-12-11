"""Centralized configuration, paths, deterministic seeds, and plot styles.

Uses relative paths anchored to the repository root (no hardcoded user directories)
and avoids forcing a headless Matplotlib backend so Jupyter embeds inline PNGs cleanly.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Repository Paths (relative to repo root)
# ---------------------------------------------------------------------------
ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT / "data"
DATA_RAW: Path = DATA_DIR / "raw"
DATA_PROC: Path = DATA_DIR / "processed"
NB_DIR: Path = ROOT / "notebooks"
SRC_DIR: Path = ROOT / "src"
FIG_DIR: Path = ROOT / "figures"
RES_DIR: Path = ROOT / "results"
MODELS_DIR: Path = ROOT / "models"
DOCS_DIR: Path = ROOT / "docs"
REPORTS_DIR: Path = ROOT / "reports"
SCRIPTS_DIR: Path = ROOT / "scripts"
TESTS_DIR: Path = ROOT / "tests"

RAW_CORPUS_CSV: Path = DATA_RAW / "sib200_multilingual_raw.csv"
DATASET_CSV: Path = DATA_PROC / "voices_dataset.csv"
EMBEDDINGS_NPY: Path = DATA_PROC / "embeddings.npy"
DATA_PROFILE_JSON: Path = RES_DIR / "data_profile.json"
STAGE1_METRICS_JSON: Path = RES_DIR / "stage1_metrics.json"
STAGE2_METRICS_JSON: Path = RES_DIR / "stage2_metrics.json"
STAGE3_METRICS_JSON: Path = RES_DIR / "stage3_metrics.json"
STAGE4_METRICS_JSON: Path = RES_DIR / "stage4_metrics.json"

# ---------------------------------------------------------------------------
# Reproducibility & Domain Configuration
# ---------------------------------------------------------------------------
SEED: int = 42
SEEDS_5: list[int] = [42, 43, 44, 45, 46]
BOOTSTRAP_RUNS: int = 20

EMBED_MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

LANGUAGE_META: dict[str, dict[str, str]] = {
    "eng_Latn": {"code": "en", "name": "English", "script": "Latin"},
    "rus_Cyrl": {"code": "ru", "name": "Russian", "script": "Cyrillic"},
    "kaz_Cyrl": {"code": "kk", "name": "Kazakh", "script": "Cyrillic"},
    "deu_Latn": {"code": "de", "name": "German", "script": "Latin"},
}

THESIS_STATEMENT: str = "In multilingual text, clusters capture language before meaning."

# ---------------------------------------------------------------------------
# Colorblind-Safe Okabe-Ito Palette
# ---------------------------------------------------------------------------
PALETTE: dict[str, str] = {
    "navy": "#0F2C59",
    "teal": "#0D9488",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "slate": "#475569",
    "light_gray": "#E2E8F0",
    "dark": "#1E293B",
    "white": "#FFFFFF",
}

LANG_COLORS: dict[str, str] = {
    "en": PALETTE["blue"],
    "ru": PALETTE["vermilion"],
    "kk": PALETTE["green"],
    "de": PALETTE["orange"],
}

OKABE_CYCLE: list[str] = [
    PALETTE["blue"],
    PALETTE["vermilion"],
    PALETTE["green"],
    PALETTE["orange"],
    PALETTE["purple"],
    PALETTE["sky"],
    PALETTE["navy"],
]


def ensure_dirs() -> None:
    """Create all project directories if absent."""
    for d in (
        DATA_RAW,
        DATA_PROC,
        NB_DIR,
        SRC_DIR,
        FIG_DIR,
        RES_DIR,
        MODELS_DIR,
        DOCS_DIR,
        REPORTS_DIR,
        SCRIPTS_DIR,
        TESTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Set deterministic Python and NumPy RNG seeds."""
    random.seed(seed)
    np.random.seed(seed)


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_style() -> None:
    """Configure consistent publication-quality Matplotlib styling."""
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 240,
            "figure.facecolor": PALETTE["white"],
            "axes.facecolor": PALETTE["white"],
            "axes.edgecolor": PALETTE["slate"],
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": PALETTE["light_gray"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "axes.prop_cycle": mpl.cycler(color=OKABE_CYCLE),
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": PALETTE["white"],
            "legend.edgecolor": PALETTE["light_gray"],
            "legend.fontsize": 9.0,
            "font.family": "DejaVu Sans",
        }
    )


def save_fig(fig: Any, filename: str, close: bool = False) -> Path:
    """Save figure under ``figures/<filename>`` at 240 DPI."""
    ensure_dirs()
    out = FIG_DIR / filename
    fig.savefig(out, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    if close:
        import matplotlib.pyplot as plt

        plt.close(fig)
    return out
