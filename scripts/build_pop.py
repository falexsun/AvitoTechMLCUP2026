"""Популярность объявления у ДРУГИХ пользователей того же периода (по их историям) — признак для нейросети.

Идея — из 1-го места RecSys Challenge 2024: самый сильный сигнал там — что делают с объявлением другие
пользователи в тот же период. Метки лент не используются, только истории (данные соревнования).

Период: val (3 дня) и test (4 дня) — целиком; train (14 дней) режется на 4 блока по 3.5 дня.
Плотность: в test ~27 тыс. пользователей на период, в train — 2.4 млн, поэтому в каждом блоке train берём случайные
27 тыс. пользователей: шум счётчиков как в test. Пользователь даёт свою самую позднюю ленту периода, из её истории —
уникальные объявления среди 32 свежих событий (отдельно действия и просмотры) и среди всех hist_len событий.
Свой вклад пользователя вычитается (иначе в train виден собственный будущий клик).

Признаки (на 10 тыс. пользователей периода, log1p): pop_act, pop_view, pop_any.

ВНИМАНИЕ: в историях нет времени событий, поэтому счётчик включает и события после ленты (как «поздние ленты»).
Допустимость — уточнить по правилам, прежде чем использовать в сабмите.

uv run python scripts/build_pop.py --out pop/v1
"""

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg
from avito_cup.paths import CACHE_DIR

RECENT = 32
FEATS = ["pop_act", "pop_view", "pop_any"]
VIEW = 1


def periods(split: str) -> pl.DataFrame:
    """feed_id, user_id, period."""
    d = pl.scan_parquet(impression_files(split)).select("feed_id", "user_id", "timestamp").collect()
    if split != "train":
        return d.select("feed_id", "user_id", period=pl.lit(0, pl.Int8))
    t0 = d["timestamp"].min()
    return d.select(
        "feed_id", "user_id", period=((pl.col("timestamp") - t0) // int(3.5 * 86400)).clip(0, 3).cast(pl.Int8)
    )


def contributions(split: str, feeds: pl.DataFrame, hist_len: int) -> pl.DataFrame:
    """(period, user_id, item_id) -> флаги act / view / any по истории выбранной ленты пользователя."""
    h = (
        pl.scan_parquet(impression_files(split))
        .select("feed_id", "history__item_id", "history__event_type")
        .join(feeds.lazy().select("feed_id", "user_id", "period"), on="feed_id")
        .with_columns(pl.col("history__item_id", "history__event_type").list.head(hist_len))
        .with_columns(i=pl.int_ranges(0, pl.col("history__item_id").list.len()))
        .explode("history__item_id", "history__event_type", "i")
        .drop_nulls("history__item_id")
        .filter(pl.col("history__item_id") > 0)
        .group_by("period", "user_id", item_id=pl.col("history__item_id"))
        .agg(
            act=((pl.col("i") < RECENT) & (pl.col("history__event_type") != VIEW)).any(),
            view=((pl.col("i") < RECENT) & (pl.col("history__event_type") == VIEW)).any(),
            any=pl.lit(True),
        )
        .collect()
    )
    return h.with_columns(pl.col("act", "view", "any").cast(pl.Int32))


@click.command()
@click.option("--out", default="pop/v1")
@click.option("--users", type=int, default=27_000, help="Пользователей на период в train (как в test).")
@click.option("--hist-len", type=int, default=256)
@click.option("--seed", type=int, default=0)
@click.option("--splits", default="val,test,train")
def main(out, users, hist_len, seed, splits):
    out_dir = CACHE_DIR / out
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in splits.split(","):
        per = periods(split)
        last = per.join(
            pl.scan_parquet(impression_files(split)).select("feed_id", "timestamp").collect(), on="feed_id"
        ).sort("timestamp")
        last = last.group_by("period", "user_id").agg(pl.col("feed_id").last())
        if split == "train":  # плотность как в test
            last = last.with_columns(r=pl.int_range(pl.len()).shuffle(seed).over("period")).filter(pl.col("r") < users)
        n_users = last.group_by("period").len().rename({"len": "n_users"})
        logger.info(f"{split}: пользователей в выборке по периодам {dict(n_users.sort('period').iter_rows())}")
        contrib = contributions(split, last, hist_len)
        cnt = contrib.group_by("period", "item_id").agg(pl.col("act", "view", "any").sum())
        own = contrib.rename({"act": "o_act", "view": "o_view", "any": "o_any"})

        parts = []
        files = impression_files(split)
        for i in range(0, len(files), 32):
            c = (
                pl.read_parquet(files[i : i + 32], columns=["feed_id", "user_id", "item_id"])
                .join(per.select("feed_id", "period"), on="feed_id")
                .explode("item_id")
                .join(cnt, on=["period", "item_id"], how="left")
                .join(own, on=["period", "user_id", "item_id"], how="left")  # свой вклад — только из своего периода
                .join(n_users, on="period")
            )
            exprs = []
            for f in ("act", "view", "any"):
                v = (pl.col(f).fill_null(0) - pl.col(f"o_{f}").fill_null(0)).clip(0)
                exprs.append((v * 1e4 / pl.col("n_users")).log1p().cast(pl.Float32).alias(f"pop_{f}"))
            parts.append(c.select("feed_id", "item_id", *exprs).unique(["feed_id", "item_id"]))
        res = pl.concat(parts)
        res.write_parquet(out_dir / f"{split}.parquet")
        nz = {f: float((res[f] > 0).mean()) for f in FEATS}
        logger.info(f"{split}: {len(res):,} кандидатов, доля ненулевых {nz} -> {out_dir / f'{split}.parquet'}")
        if split == "val":
            val = (
                pl.read_parquet(files, columns=["feed_id", "item_id", "target"])
                .explode("item_id", "target")
                .join(res, on=["feed_id", "item_id"], how="left")
            )
            f, t = val["feed_id"].to_numpy(), val["target"].to_numpy()
            rng = np.random.default_rng(0).random(len(val)) * 1e-6  # ничьи
            for k in FEATS:
                logger.info(
                    f"val: NDCG одного {k} {ndcg(f, t, val[k].fill_null(0).to_numpy() + rng):.4f} (случайный ~0.29)"
                )


if __name__ == "__main__":
    main()
