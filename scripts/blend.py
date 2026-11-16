"""Ансамбль моделей: z-нормировка скоров внутри ленты и взвешенная сумма; веса подбираются по сетке на val.

uv run python scripts/blend.py \\
    --member cb=outputs/models/<cb>/val_scores.parquet,outputs/submissions/<cb>.parquet \\
    --member nn=outputs/models/<nn>/val_scores.parquet,outputs/models/<nn>/test_scores.parquet \\
    --name blend_cb_nn

Файлы скоров: feed_id, item_id, score. Веса — неотрицательные, сумма 1, шаг --step.
"""

import itertools
import json

import click
import numpy as np
import polars as pl
from loguru import logger

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg
from avito_cup.paths import SUBMISSIONS_DIR
from avito_cup.submission import save_submission
from avito_cup.utils import log_experiment

KEYS = ["feed_id", "item_id"]


def zscore(c: str) -> pl.Expr:
    x = pl.col(c)
    return ((x - x.mean().over("feed_id")) / (x.std().over("feed_id") + 1e-6)).fill_nan(0).fill_null(0)


def load(base: pl.DataFrame, paths: dict[str, str]) -> pl.DataFrame:
    df = base
    for name, path in paths.items():
        s = pl.read_parquet(path).select(
            pl.col("feed_id").cast(base["feed_id"].dtype),
            pl.col("item_id").cast(base["item_id"].dtype),
            pl.col("score").alias(name),
        )
        df = df.join(s.unique(KEYS), on=KEYS, how="left")
        if df[name].null_count():
            raise ValueError(f"{name}: нет скоров для {df[name].null_count():,} кандидатов ({path})")
    return df.with_columns(zscore(n).alias(n) for n in paths)


@click.command()
@click.option("--member", "members", multiple=True, required=True, help="name=val_scores,test_scores")
@click.option("--name", required=True)
@click.option("--step", type=float, default=0.05)
def main(members, name, step):
    val_paths, test_paths = {}, {}
    for m in members:
        n, paths = m.split("=", 1)
        val_paths[n], test_paths[n] = paths.split(",")
    names = list(val_paths)

    val = pl.read_parquet(impression_files("val"), columns=[*KEYS, "target"]).explode("item_id", "target")
    val = load(val, val_paths)
    f, t = val["feed_id"].to_numpy(), val["target"].to_numpy()
    for n in names:
        logger.info(f"{n}: val ndcg {ndcg(f, t, val[n].to_numpy()):.4f}")

    grid = np.round(np.arange(0, 1 + 1e-9, step), 4)
    results = []
    for w in itertools.product(grid, repeat=len(names) - 1):
        if sum(w) > 1 + 1e-9:
            continue
        weights = [*w, round(1 - sum(w), 4)]
        score = sum(wi * val[n].to_numpy() for wi, n in zip(weights, names, strict=True))
        results.append((ndcg(f, t, score), weights))
    results.sort(key=lambda r: -r[0])
    best, weights = results[0]
    for r, w in results[:5]:
        logger.info(f"val {r:.4f} при весах {dict(zip(names, w, strict=True))}")

    test = pl.read_parquet(impression_files("test"), columns=KEYS).explode("item_id")
    test = load(test, test_paths)
    sub = test.select(*KEYS, score=sum(wi * pl.col(n) for wi, n in zip(weights, names, strict=True)))
    path = save_submission(sub, SUBMISSIONS_DIR / f"{name}.parquet")
    wd = dict(zip(names, weights, strict=True))
    log_experiment(name, {"members": {n: [val_paths[n], test_paths[n]] for n in names}, "weights": wd}, {"ndcg": best})
    logger.info(f"лучший val {best:.4f}, веса {json.dumps(wd)} -> {path}")


if __name__ == "__main__":
    main()
