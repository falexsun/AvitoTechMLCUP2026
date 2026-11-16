"""Посчитать статистики объявлений для признаков v2 (data/processed/item_stats/).

uv run python scripts/build_item_stats.py

- train_fold_stats.parquet — показы, клики и позиции по (item_id, fold) из train (для out-of-fold);
- prior.json — глобальные CTR и средняя позиция (для сглаживания);
- {train,val,test}_freq.parquet — доля лент своего сплита с объявлением (без таргета).
"""

import json
import time

import click
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.features.item_stats import build_split_freq, build_train_fold_stats
from avito_cup.paths import CACHE_DIR

STATS_DIR = CACHE_DIR / "item_stats"


@click.command()
def main():
    t = time.time()
    prior = build_train_fold_stats(impression_files("train"), STATS_DIR / "train_fold_stats.parquet")
    (STATS_DIR / "prior.json").write_text(json.dumps(prior))
    logger.info(f"train fold stats: prior={prior}, {time.time() - t:.0f} с")
    for split in ("train", "val", "test"):
        build_split_freq(impression_files(split), STATS_DIR / f"{split}_freq.parquet")
        logger.info(f"{split} freq: {time.time() - t:.0f} с")


if __name__ == "__main__":
    main()
