"""Граф co-visitation и признаки cv_* (data/processed/covis/).

uv run python scripts/build_covis.py                 # граф (если нет) + признаки val, test и train (те же 256 файлов, что в кэше v2)
uv run python scripts/build_covis.py --train-files 64
"""

import time

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.features.covis import build_graph, build_sources, covis_features, relative
from avito_cup.paths import CACHE_DIR

OUT = CACHE_DIR / "covis"
CHUNK_FILES = 32


def pick(files, n):
    if not n or n >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


@click.command()
@click.option("--train-files", type=int, default=256)
@click.option("--splits", default="val,test,train")
@click.option("--window", type=int, default=2)
@click.option("--query-len", type=int, default=20)
def main(train_files: int, splits: str, window: int, query_len: int):
    t = time.time()
    graph_dir = OUT / f"graph_w{window}"
    files = {s: impression_files(s) for s in ("train", "val", "test")}
    if not (graph_dir / "pop.parquet").exists():
        hist = build_sources(files)
        logger.info(f"источники: {len(hist):,} пользователей, {time.time() - t:.0f} с")
        cand = (
            pl.concat([pl.scan_parquet(f).select(pl.col("item_id").explode()) for f in files.values()])
            .unique()
            .collect()
        )
        logger.info(f"объявлений-кандидатов: {len(cand):,}")
        build_graph(hist, cand, graph_dir, window)
        del hist, cand
        logger.info(f"граф готов, {time.time() - t:.0f} с")

    for split in splits.split(","):
        fs = pick(files[split], train_files) if split == "train" else files[split]
        out_dir = OUT / f"w{window}_q{query_len}" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        for ci in range(0, len(fs), CHUNK_FILES):
            out = out_dir / f"chunk_{ci // CHUNK_FILES:03d}_{len(fs)}.parquet"
            if out.exists():
                continue
            relative(covis_features(fs[ci : ci + CHUNK_FILES], graph_dir, query_len)).write_parquet(out)
            logger.info(f"{split}: {min(ci + CHUNK_FILES, len(fs))}/{len(fs)} файлов, {time.time() - t:.0f} с")


if __name__ == "__main__":
    main()
