"""Привычка пользователя кликать в категориях, которых мало в его истории, по его лентам train.

Оценка сверху: если знать заранее, что клик ленты val будет в «редкой» категории (доля истории ≤ 10%), признак
«остаток состава кандидатов» поднимает val до ~0.404. Нужен признак ленты, предсказывающий такие клики.
user_id общий для сплитов: считаем по train для каждого пользователя долю его кликов в редких категориях.
uv run python scripts/check_explore_user.py --train-files 256
"""

import click
import polars as pl
from loguru import logger
from sklearn.metrics import roc_auc_score

from avito_cup.data import impression_files


def pos_rare(feeds: pl.DataFrame) -> pl.DataFrame:
    """По ленте: доля кликов в категориях с долей истории ≤ 10% (и число кликов)."""
    h = feeds.select("feed_id", pl.col("history__category_id").alias("h")).explode("h").drop_nulls()
    hn = h.group_by("feed_id").agg(pl.len().alias("hn"))
    hc = h.group_by("feed_id", "h").agg(pl.len().alias("k"))
    p = (
        feeds.select("feed_id", "user_id", "category_id", "target")
        .explode(["category_id", "target"])
        .filter(pl.col("target") > 0)
        .join(hc, left_on=["feed_id", "category_id"], right_on=["feed_id", "h"], how="left")
        .join(hn, on="feed_id", how="left")
        .with_columns(((pl.col("k").fill_null(0) / pl.col("hn").fill_null(1).clip(1)) <= 0.1).alias("rare"))
    )
    return p.group_by("feed_id", "user_id").agg(pl.col("rare").mean().alias("rare"), pl.len().alias("nclk"))


@click.command()
@click.option("--train-files", type=int, default=256)
def main(train_files: int):
    cols = ["feed_id", "user_id", "category_id", "target", "history__category_id"]
    parts = []
    files = impression_files("train")[:train_files]
    for i in range(0, len(files), 32):
        parts.append(pos_rare(pl.read_parquet(files[i : i + 32], columns=cols)))
    tr = pl.concat(parts)
    glob = tr["rare"].mean()
    u = tr.group_by("user_id").agg(pl.col("rare").sum().alias("s"), pl.len().alias("n"))
    logger.info(f"train: {len(tr):,} лент с кликом, доля «редких» {glob:.3f}, пользователей {len(u):,}")
    va = pos_rare(pl.read_parquet(impression_files("val"), columns=cols))
    hv = pl.read_parquet(impression_files("val"), columns=["feed_id", "history__category_id", "category_id"]).select(
        "feed_id",
        pl.col("history__category_id").list.len().alias("hlen"),
        pl.col("history__category_id").list.n_unique().alias("hcat"),
        pl.col("category_id").list.n_unique().alias("ccat"),
    )
    va = va.join(u, on="user_id", how="left").join(hv, on="feed_id")
    va = va.with_columns(
        ((pl.col("s").fill_null(0) + 5 * glob) / (pl.col("n").fill_null(0) + 5)).alias("u_explore"),
        pl.col("n").fill_null(0).alias("u_n"),
    )
    y = (va["rare"] > 0.5).to_numpy().astype(int)
    logger.info(f"val: лент {len(va):,}, «редких» {y.mean():.3f}, с лентами в train {(va['u_n'] > 0).mean():.3f}")
    for col in ["u_explore", "hlen", "hcat", "ccat"]:
        x = va[col].to_numpy().astype(float)
        logger.info(f"{col}: AUC {roc_auc_score(y, x):.3f}")
    k = va["u_n"].to_numpy() >= 5
    logger.info(
        f"u_explore, у кого ≥ 5 лент в train ({k.mean():.1%}): AUC {roc_auc_score(y[k], va['u_explore'].to_numpy()[k]):.3f}"
    )


if __name__ == "__main__":
    main()
