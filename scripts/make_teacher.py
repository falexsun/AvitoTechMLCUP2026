"""Скоры «учителя» для дистилляции: взвешенная сумма z-оценок участников ансамбля (как в blend.py) на val и test.

uv run python scripts/make_teacher.py --name r20 \\
    --member 0.44=outputs/models/<run>/val_scores.parquet,outputs/models/<run>/test_scores_ft.parquet ...
-> outputs/teachers/<name>_{val,test}.parquet (feed_id, item_id, score); дальше train_nn.py --distill ... --distill-split.

--scale умножает итоговый скор: цель дистилляции — softmax по нему внутри ленты, больше scale — острее цель.
Скоры участников на val — без дообучения на val (метки val учитель не видел, кроме выбора весов и чекпойнта).
"""

from pathlib import Path

import click
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg

KEYS = ["feed_id", "item_id"]


def zscore(c: str) -> pl.Expr:
    x = pl.col(c)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0)


@click.command()
@click.option("--name", required=True)
@click.option("--member", "members", multiple=True, required=True, help="вес=val_scores,test_scores")
@click.option("--scale", type=float, default=1.0)
def main(name, members, scale):
    out = Path("outputs/teachers")
    out.mkdir(parents=True, exist_ok=True)
    parsed = []
    for m in members:
        w, paths = m.split("=", 1)
        parsed.append((float(w), paths.split(",")))
    for k, split in enumerate(["val", "test"]):
        cols = [*KEYS, "target"] if split == "val" else KEYS
        df = pl.read_parquet(impression_files(split), columns=cols).explode(cols[1:])
        for i, (_, paths) in enumerate(parsed):
            s = pl.read_parquet(paths[k]).select(
                pl.col("feed_id").cast(df["feed_id"].dtype),
                pl.col("item_id").cast(df["item_id"].dtype),
                pl.col("score").alias(f"m{i}"),
            )
            df = df.join(s.unique(KEYS), on=KEYS, how="left")
            if df[f"m{i}"].null_count():
                raise ValueError(f"{paths[k]}: нет скоров для {df[f'm{i}'].null_count():,} кандидатов")
        df = df.with_columns(zscore(f"m{i}").alias(f"m{i}") for i in range(len(parsed)))
        df = df.with_columns(score=scale * sum(w * pl.col(f"m{i}") for i, (w, _) in enumerate(parsed)))
        if split == "val":
            logger.info(
                f"учитель {name}: val NDCG {ndcg(df['feed_id'].to_numpy(), df['target'].to_numpy(), df['score'].to_numpy()):.5f}"
            )
        df.select(*KEYS, "score").write_parquet(out / f"{name}_{split}.parquet")
        logger.info(f"{split}: {len(df):,} кандидатов -> {out / f'{name}_{split}.parquet'}")


if __name__ == "__main__":
    main()
