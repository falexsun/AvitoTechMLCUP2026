"""item2vec по историям пользователей (2 фолда по user_id) и признаки i2v_* (data/processed/i2v/).

uv run --extra i2v python scripts/build_item2vec.py
"""

import time

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.features.covis import build_sources
from avito_cup.features.item2vec import i2v_features, train_models
from avito_cup.paths import CACHE_DIR

OUT = CACHE_DIR / "i2v"
CHUNK = 32


def pick(files, n):
    if not n or n >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


@click.command()
@click.option("--train-files", type=int, default=512)
@click.option("--splits", default="val,test,train")
@click.option("--workers", type=int, default=12)
def main(train_files: int, splits: str, workers: int):
    t = time.time()
    model_dir = OUT / "model"
    if not (model_dir / "vectors_1.npy").exists():
        hist = build_sources({s: impression_files(s) for s in ("train", "val", "test")})
        train_models(hist, model_dir, workers)
        del hist
        logger.info(f"модели item2vec готовы, {time.time() - t:.0f} с")
    for split in splits.split(","):
        fs = pick(impression_files(split), train_files) if split == "train" else impression_files(split)
        out_dir = OUT / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(fs), CHUNK):
            path = out_dir / f"chunk_{i // CHUNK:03d}.parquet"
            if path.exists():
                continue
            f = i2v_features(fs[i : i + CHUNK], model_dir)
            f = f.with_columns(
                (pl.col(c).rank("average").over("feed_id") / pl.len().over("feed_id"))
                .cast(pl.Float32)
                .alias(f"{c}_rank")
                for c in ("i2v_max", "i2v_prof")
            )
            f.write_parquet(path)
            logger.info(f"{split}: {min(i + CHUNK, len(fs))}/{len(fs)}, {time.time() - t:.0f} с")


if __name__ == "__main__":
    main()
