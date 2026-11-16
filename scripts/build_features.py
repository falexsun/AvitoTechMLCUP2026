"""Посчитать признаки (кандидат × история) и сложить кэш по файлам в data/processed/<version>/<split>/.

v1 — сходства с пользователем и историей, категории, относительные признаки внутри ленты.
v2 — v1 + сходства внутри категории кандидата + статистики объявлений
     (перед сборкой v2: uv run python scripts/build_item_stats.py).

uv run python scripts/build_features.py --split val
uv run python scripts/build_features.py --split train --n-files 64 --workers 20 --version v2

Готовые файлы пропускаются, поэтому запуск можно прерывать и продолжать.
"""

import os

# Параллелим по файлам, поэтому BLAS внутри каждого процесса — в один поток (иначе процессы душат друг друга).
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "POLARS_MAX_THREADS",
):
    os.environ.setdefault(_var, "1")

import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import click  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from loguru import logger  # noqa: E402

from avito_cup.data import (  # noqa: E402
    CANDIDATE_COLUMNS,
    HISTORY_COLUMNS,
    explode_candidates,
    impression_files,
    load_item_embeddings,
)
from avito_cup.features.embeddings import user_item_similarity  # noqa: E402
from avito_cup.features.history import RELATIVE_BASE, add_relative_features, history_features  # noqa: E402
from avito_cup.features.item_stats import attach_item_stats  # noqa: E402
from avito_cup.paths import CACHE_DIR  # noqa: E402

VERSIONS = ("v1", "v2")
STATS_DIR = CACHE_DIR / "item_stats"
RELATIVE_V2 = [*RELATIVE_BASE, "f2", "f3", "f4", "f5", "hc_cos_max", "it_ctr", "it_posn", "it_split_freq"]


def pick_files(files: list[Path], n_files: int | None) -> list[Path]:
    """n файлов, равномерно разнесённых по списку (каждый файл train покрывает весь период — порядок не важен)."""
    if not n_files or n_files >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n_files).round().astype(int)]


def build_one(split: str, path: Path, out: Path, version: str = "v1") -> tuple[str, int, float]:
    t = time.time()
    feeds = pl.read_parquet(path)
    cols = ["feed_id", "user_id", "timestamp", "user_embedding", *CANDIDATE_COLUMNS, *HISTORY_COLUMNS]
    cols += [c for c in ("target", "pos") if c in feeds.columns]
    feeds = feeds.select(cols)
    emb = load_item_embeddings(split)

    rows = explode_candidates(feeds).collect()
    sims = user_item_similarity(feeds, emb)
    hist = history_features(feeds, emb, samecat=version == "v2")
    frame = pl.concat([rows, sims, hist], how="horizontal")
    if version == "v2":
        prior = json.loads((STATS_DIR / "prior.json").read_text())
        frame = attach_item_stats(
            frame, split, STATS_DIR / "train_fold_stats.parquet", STATS_DIR / f"{split}_freq.parquet", prior
        )
        frame = add_relative_features(frame, RELATIVE_V2)
    else:
        frame = add_relative_features(frame)

    tmp = out.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd")
    tmp.rename(out)
    return path.name, len(frame), time.time() - t


@click.command()
@click.option("--split", type=click.Choice(["train", "val", "test"]), required=True)
@click.option("--n-files", type=int, default=None, help="Сколько файлов взять (равномерно); по умолчанию все.")
@click.option("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
@click.option("--version", type=click.Choice(VERSIONS), default="v1")
def main(split: str, n_files: int | None, workers: int, version: str):
    out_dir = CACHE_DIR / version / split
    out_dir.mkdir(parents=True, exist_ok=True)
    files = pick_files(impression_files(split), n_files)
    todo = [(f, out_dir / f.name) for f in files if not (out_dir / f.name).exists()]
    logger.info(f"{split}: {len(files)} файлов, осталось {len(todo)}, workers={workers} -> {out_dir}")

    t = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(build_one, split, f, out, version) for f, out in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            name, n, sec = fut.result()
            logger.info(f"[{i}/{len(todo)}] {name}: {n:,} строк за {sec:.0f} с; всего {time.time() - t:.0f} с")


if __name__ == "__main__":
    main()
