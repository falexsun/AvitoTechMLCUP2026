"""Признаки «состояния категории» кандидата по истории (data/processed/catstate/<split>/).

Идея из доклада победителей: если по категории была серия действий, а потом она пропала из истории,
пользователь, скорее всего, уже купил — категория «закрыта». Позиция 0 — самое свежее событие.

uv run python scripts/build_catstate.py
"""

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.paths import CACHE_DIR

CATSTATE_FEATURES = ["cs_last_act_pos", "cs_n_after_act", "cs_views_after_act", "cs_closed", "cs_n_recent10"]
NONE_POS = 256


def pick(files, n):
    if not n or n >= len(files):
        return files
    return [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]


def catstate(files) -> pl.DataFrame:
    df = pl.read_parquet(
        files, columns=["feed_id", "item_id", "category_id", "history__category_id", "history__event_type"]
    )
    ev = (
        df.select("feed_id", pl.col("history__category_id").alias("cat"), pl.col("history__event_type").alias("typ"))
        .with_columns(pl.int_ranges(0, pl.col("cat").list.len()).alias("pos"))
        .explode("cat", "typ", "pos")
        .drop_nulls("cat")
    )
    last_act = pl.col("pos").filter(pl.col("typ") != 1).min()
    agg = ev.group_by("feed_id", "cat").agg(
        cs_last_act_pos=last_act.fill_null(NONE_POS).cast(pl.Float32),
        cs_n_after_act=pl.col("pos").filter(pl.col("pos") < last_act).len().cast(pl.Float32),
        cs_views_after_act=pl.col("pos")
        .filter((pl.col("pos") < last_act) & (pl.col("typ") == 1))
        .len()
        .cast(pl.Float32),
        cs_n_recent10=(pl.col("pos") < 10).sum().cast(pl.Float32),
    )
    agg = agg.with_columns(
        cs_closed=(
            (pl.col("cs_last_act_pos") < NONE_POS) & (pl.col("cs_n_after_act") == 0) & (pl.col("cs_last_act_pos") >= 10)
        ).cast(pl.Float32)
    )
    cands = df.select("feed_id", "item_id", pl.col("category_id").alias("cat")).explode("item_id", "cat")
    out = cands.join(agg, on=["feed_id", "cat"], how="left").with_columns(
        pl.col("cs_last_act_pos").fill_null(NONE_POS),
        pl.col("cs_n_after_act", "cs_views_after_act", "cs_closed", "cs_n_recent10").fill_null(0),
    )
    return out.select("feed_id", "item_id", *CATSTATE_FEATURES).unique(["feed_id", "item_id"])


@click.command()
@click.option("--train-files", type=int, default=256)
def main(train_files: int):
    for split in ("val", "test", "train"):
        fs = pick(impression_files(split), train_files) if split == "train" else impression_files(split)
        out = CACHE_DIR / "catstate" / split
        out.mkdir(parents=True, exist_ok=True)
        for i in range(0, len(fs), 32):
            path = out / f"chunk_{i // 32:03d}.parquet"
            if not path.exists():
                catstate(fs[i : i + 32]).write_parquet(path)
        logger.info(f"catstate {split}: {len(fs)} файлов")


if __name__ == "__main__":
    main()
