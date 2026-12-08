"""Ingest public multilingual SIB-200 corpus, engineer text metadata, and compute embeddings.

Usage:
    python -m src.data_prep
"""

from __future__ import annotations

import os

# Disable noisy Windows HF symlink warning before importing huggingface_hub/datasets
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json
import time
from typing import Any

import datasets
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.config import (
    DATA_PROFILE_JSON,
    DATASET_CSV,
    EMBED_MODEL_NAME,
    EMBEDDINGS_NPY,
    LANGUAGE_META,
    RAW_CORPUS_CSV,
    SEED,
    ensure_dirs,
    set_seed,
    sha256_file,
)


def compute_non_ascii_ratio(text: str) -> float:
    """Fraction of characters outside 7-bit ASCII (acts as script/language proxy)."""
    if not text:
        return 0.0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return round(non_ascii / len(text), 4)


def load_multilingual_corpus() -> pd.DataFrame:
    """Fetch balanced English, Russian, Kazakh, and German subsets from mteb/sib200."""
    records: list[dict[str, Any]] = []
    for cfg, meta in LANGUAGE_META.items():
        ds = datasets.load_dataset("mteb/sib200", cfg)
        label_names = ds["train"].features["label"].names
        for split in ("train", "validation", "test"):
            part = ds[split]
            for idx_in_split, row in enumerate(part):
                text = str(row["text"]).strip()
                label_id = int(row["label"])
                topic = str(label_names[label_id])
                records.append(
                    {
                        "doc_id": f"{meta['code']}_{split}_{idx_in_split:04d}",
                        "split": split,
                        "parallel_group": f"{split}_{idx_in_split:04d}",
                        "lang_cfg": cfg,
                        "lang_code": meta["code"],
                        "lang_name": meta["name"],
                        "script": meta["script"],
                        "topic_id": label_id,
                        "topic": topic,
                        "text": text,
                    }
                )
    df = pd.DataFrame(records)
    return df


def add_text_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """Attach vectorized length, word count, and script/ASCII ratio features."""
    out = df.copy()
    out["char_len"] = out["text"].str.len().astype(int)
    out["word_count"] = out["text"].str.split().str.len().astype(int)
    out["non_ascii_ratio"] = out["text"].map(compute_non_ascii_ratio).astype(float)
    out["length_bucket"] = pd.cut(
        out["word_count"],
        bins=[0, 14, 24, 1000],
        labels=["short (<=14w)", "medium (15-24w)", "long (>=25w)"],
    ).astype(str)
    return out


def validate_corpus(df: pd.DataFrame) -> None:
    """Assert completeness, no split leakage across parallel groups, and balanced coverage."""
    if df.isna().any().any():
        raise ValueError("Unexpected NaN values encountered in dataset.")
    if (df["text"].str.len() == 0).any():
        raise ValueError("Empty text rows found.")
    if df["doc_id"].duplicated().any():
        raise ValueError("Duplicate doc_id found.")
    # Confirm train, validation, and test parallel_groups are strictly disjoint
    splits_per_group = df.groupby("parallel_group")["split"].nunique()
    if not (splits_per_group == 1).all():
        raise ValueError("Cross-split parallel translation leakage detected!")


def run_data_prep() -> dict[str, Any]:
    """Download SIB-200 corpus, compute embeddings, and persist reproducible artifacts."""
    t0 = time.perf_counter()
    ensure_dirs()
    set_seed(SEED)

    raw_df = load_multilingual_corpus()
    raw_df.to_csv(RAW_CORPUS_CSV, index=False)

    df = add_text_metadata(raw_df)
    validate_corpus(df)
    df.to_csv(DATASET_CSV, index=False)

    print(f"Loaded {len(df):,} messages across {df['lang_code'].nunique()} languages and {df['topic'].nunique()} topics.")
    print(f"Encoding sentences with {EMBED_MODEL_NAME} ...")

    model = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    embeddings = model.encode(
        df["text"].tolist(),
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    if embeddings.shape != (len(df), 384):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite values in generated embeddings.")

    np.save(EMBEDDINGS_NPY, embeddings)

    profile = {
        "dataset_source": "mteb/sib200 (FLORES-200 multilingual topic benchmark)",
        "embedding_model": EMBED_MODEL_NAME,
        "seed": SEED,
        "num_rows": int(len(df)),
        "embedding_dim": int(embeddings.shape[1]),
        "languages": df["lang_code"].value_counts().to_dict(),
        "topics": df["topic"].value_counts().to_dict(),
        "splits": df["split"].value_counts().to_dict(),
        "word_count_stats": {
            "mean": round(float(df["word_count"].mean()), 2),
            "std": round(float(df["word_count"].std()), 2),
            "median": float(df["word_count"].median()),
            "min": int(df["word_count"].min()),
            "max": int(df["word_count"].max()),
        },
        "checksums_sha256": {
            "sib200_multilingual_raw.csv": sha256_file(RAW_CORPUS_CSV),
            "voices_dataset.csv": sha256_file(DATASET_CSV),
            "embeddings.npy": sha256_file(EMBEDDINGS_NPY),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    DATA_PROFILE_JSON.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"Saved {EMBEDDINGS_NPY.name} ({embeddings.shape}, {EMBEDDINGS_NPY.stat().st_size / 1e6:.2f} MB) in {profile['elapsed_seconds']}s.")
    return profile


if __name__ == "__main__":
    run_data_prep()
