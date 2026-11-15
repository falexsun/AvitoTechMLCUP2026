"""Сборка и проверка сабмита: feed_id int32, item_id int32, score float32 — ровно пары из sample_submission."""

from pathlib import Path

import polars as pl

from avito_cup.paths import sample_submission_path

KEYS = ["feed_id", "item_id"]


def validate_submission(sub: pl.DataFrame, sample: pl.DataFrame | None = None) -> None:
    if sample is None:
        sample = pl.read_parquet(sample_submission_path(), columns=KEYS)
    missing_cols = {*KEYS, "score"} - set(sub.columns)
    if missing_cols:
        raise ValueError(f"Missing columns: {missing_cols}")
    if sub.select(KEYS).is_duplicated().any():
        raise ValueError("Duplicate (feed_id, item_id) pairs")
    if sub["score"].null_count() or not sub["score"].is_finite().all():
        raise ValueError("score contains null/NaN/inf")
    if len(sub) != len(sample):
        raise ValueError(f"Row count {len(sub)} != sample {len(sample)}")
    joined = sample.join(sub.select(*KEYS, "score"), on=KEYS, how="left")
    if joined["score"].null_count():
        raise ValueError(f"{joined['score'].null_count()} sample pairs are missing in submission")


def save_submission(sub: pl.DataFrame, path: Path) -> Path:
    sub = sub.select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), pl.col("score").cast(pl.Float32)
    )
    validate_submission(sub)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    sub.write_parquet(path, compression="zstd")
    return path
