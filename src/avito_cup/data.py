"""Чтение лент (impressions) и таблиц эмбеддингов.

Важно:
- одна строка impressions = одна лента; массивы длины M (кандидаты) разворачиваются совместно;
- индекс эмбеддинга -1 = отсутствует (НЕ использовать как индекс numpy);
- int8 -> float32 до любых скалярных произведений/норм;
- таблицы эмбеддингов у train/val/test свои, item_id общий.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import polars as pl

from avito_cup.paths import split_dir

CANDIDATE_COLUMNS = ["item_id", "category_id", "f1", "f2", "f3", "f4", "f5", "item_id__embedding_idx"]
HISTORY_COLUMNS = [
    "history__item_id",
    "history__category_id",
    "history__event_type",
    "history__event_source",
    "history__item_id__embedding_idx",
]
EMB_DIM = 128


def impression_files(split: str) -> list[Path]:
    return sorted((split_dir(split) / "impressions").glob("*.parquet"))


def scan_impressions(split: str, n_files: int | None = None) -> pl.LazyFrame:
    """Lazy-скан лент. n_files — взять только первые N parquet-файлов (быстрые эксперименты)."""
    files = impression_files(split)
    if not files:
        raise FileNotFoundError(f"No parquet files for split {split!r} in {split_dir(split)}")
    return pl.scan_parquet(files[:n_files] if n_files else files)


def has_target(split: str) -> bool:
    return "target" in scan_impressions(split, n_files=1).collect_schema()


def explode_candidates(feeds: pl.LazyFrame | pl.DataFrame, extra: list[str] | None = None) -> pl.LazyFrame:
    """Развернуть ленты в строки «лента × кандидат» (все списки длины M совместно)."""
    lf = feeds.lazy()
    schema = lf.collect_schema()
    list_cols = [c for c in [*CANDIDATE_COLUMNS, "target", "pos"] if c in schema]
    keep = ["feed_id", "user_id", "timestamp", *(extra or [])]
    return (
        lf.select(*keep, *list_cols)
        .with_columns(pl.int_ranges(0, pl.col("item_id").list.len()).alias("cand_idx"))
        .explode([*list_cols, "cand_idx"])
    )


@cache
def load_item_embeddings(split: str) -> np.memmap:
    """memmap (N, 128) int8 — читается лениво, в память целиком не грузится."""
    emb_dir = split_dir(split) / "item_embeddings"
    meta = json.loads((emb_dir / "data.meta").read_text())
    return np.memmap(
        emb_dir / "data.memmap", mode="r", dtype=meta["dtype"], shape=tuple(meta["shape"]), order=meta["order"]
    )


def gather_embeddings(embeddings: np.memmap, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Вернуть (vectors float32 [n, 128], missing bool [n]); для -1 вектор нулевой."""
    indices = np.asarray(indices, dtype=np.int64)
    missing = indices < 0
    out = np.zeros((len(indices), embeddings.shape[1]), dtype=np.float32)
    if (~missing).any():
        out[~missing] = embeddings[indices[~missing]].astype(np.float32)
    return out, missing
