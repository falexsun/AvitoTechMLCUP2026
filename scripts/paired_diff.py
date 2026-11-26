"""Парная разница двух моделей по лентам val: среднее ΔNDCG и стандартная ошибка.

uv run python scripts/paired_diff.py outputs/models/<A> outputs/models/<B>   # B − A
"""

import click
import numpy as np
import polars as pl

from avito_cup.data import impression_files
from avito_cup.metrics import ndcg_per_feed


def per_feed(val: pl.DataFrame, model_dir: str) -> np.ndarray:
    s = pl.read_parquet(f"{model_dir}/val_scores.parquet", columns=["feed_id", "item_id", "score"])
    s = s.unique(["feed_id", "item_id"]).with_columns(pl.col("feed_id", "item_id").cast(pl.Int32))
    d = val.join(s, on=["feed_id", "item_id"], how="left").sort("feed_id")
    if d["score"].null_count():
        raise ValueError(f"{model_dir}: нет скоров для {d['score'].null_count():,} кандидатов")
    return ndcg_per_feed(d["feed_id"].to_numpy(), d["target"].to_numpy(), d["score"].to_numpy())


@click.command()
@click.argument("a")
@click.argument("b")
def main(a, b):
    val = pl.read_parquet(impression_files("val"), columns=["feed_id", "item_id", "target"]).explode(
        "item_id", "target"
    )
    val = val.with_columns(pl.col("feed_id", "item_id").cast(pl.Int32))
    na, nb = per_feed(val, a), per_feed(val, b)
    d = nb - na
    print(f"A {na.mean():.5f}  B {nb.mean():.5f}  B − A {d.mean():+.5f} ± {d.std() / np.sqrt(len(d)):.5f}")


if __name__ == "__main__":
    main()
