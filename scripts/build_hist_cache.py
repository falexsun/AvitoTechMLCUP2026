"""Заранее построить кэш предобработанной истории (data/processed/hist_cache/) для train_nn.

Без кэша каждый прогон со свёрткой истории заново читает и сворачивает ~600 млн событий train
(на загруженном сервере это добавляло ~40 минут к загрузке). Ключ кэша — набор файлов и флаги предобработки,
поэтому строить нужно ровно те варианты, с которыми будут запускаться прогоны.

uv run python scripts/build_hist_cache.py --variant dedup,stream_pos --variant dedup --variant clean_codes
"""

import time

import click
import numpy as np
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.models.nn_ranker import HIST_LEN, build_history_caches, get_prep, load_history_cache


def pick(files, n):  # как в train_nn.py
    if not n or n >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


@click.command()
@click.option(
    "--variant", "variants", multiple=True, required=True, help="Флаги через запятую: dedup,stream_pos,clean_codes"
)
@click.option("--train-files", type=int, default=512)
@click.option("--hist-len", type=int, default=HIST_LEN)
@click.option("--splits", default="val,test,train")
def main(variants, train_files, hist_len, splits):
    preps = []
    for v in variants:
        flags = {f: True for f in v.split(",") if f}
        unknown = set(flags) - {"dedup", "stream_pos", "clean_codes"}
        if unknown:
            raise click.BadParameter(f"неизвестные флаги: {unknown}")
        preps.append((v, get_prep(flags)))
    for split in splits.split(","):
        files = impression_files(split)
        if split == "train":
            files = pick(files, train_files)
        t = time.time()
        build_history_caches(
            files, split, hist_len, [p for _, p in preps], item_ids=False
        )  # одно чтение на все варианты
        for v, prep in preps:
            h = load_history_cache(files, split, hist_len, prep, item_ids=False)
            logger.info(
                f"{v} / {split}: {len(h['feed_id']):,} лент, {h['h_off'][-1]:,} событий, {time.time() - t:.0f} с"
            )


if __name__ == "__main__":
    main()
